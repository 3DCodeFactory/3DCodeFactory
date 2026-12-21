"""Per-task Claude Code process and loopback Anthropic Messages adapter."""
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

DEFAULT_VERSION = "2.1.251"
SUPPORTED_VERSIONS = (DEFAULT_VERSION, "2.1.220")


def check_version(version):
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"EVAL_CC_VERSION must be one of {', '.join(SUPPORTED_VERSIONS)}")
    return version


VERSION = check_version(os.getenv("EVAL_CC_VERSION", DEFAULT_VERSION))
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
COUNT_FIELDS = {"model", "messages", "system", "tools", "tool_choice", "thinking",
                "output_config", "chat_template_kwargs"}
WATCHDOGS = {"API_FORCE_IDLE_TIMEOUT": "0", "CLAUDE_ENABLE_STREAM_WATCHDOG": "0",
             "CLAUDE_ENABLE_BYTE_WATCHDOG": "0", "DISABLE_AUTOUPDATER": "1"}


def log(**values):
    print(json.dumps(values), file=sys.stderr, flush=True)


def positive(value, name):
    if not value or int(value) <= 0:
        raise ValueError(f"Missing or invalid {name}. Supply the model's actual limit.")
    return int(value)


def limits(info, context=None, output=None):
    # A serving engine can advertise a lower cap than the checkpoint.
    def minimum(*values):
        caps = [positive(v, "model limit") for v in values if v is not None]
        return min(caps) if caps else None

    ctx = positive(minimum(info.get("max_model_len"), info.get("context_length"), context),
                   "context length (EVAL_CONTEXT)")
    return ctx, minimum(ctx, info.get("max_output_tokens"), info.get("max_completion_tokens"), output)


class Endpoint:
    def __init__(self, url, model, key="", effort="max", context=None, output=None):
        self.url = urlsplit(url.rstrip("/"))
        if self.url.scheme not in ("http", "https") or not self.url.hostname or self.url.username:
            raise ValueError("Use an HTTP(S) API root without inline credentials")
        if self.url.path.endswith("/v1") or self.url.query or self.url.fragment:
            raise ValueError("Use the API root, without /v1, query or fragment")
        self.model, self.effort = model, effort
        if not model or effort not in ("max", "xhigh"):
            raise ValueError("Set EVAL_MODEL and use max or xhigh")
        self.headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                        "Connection": "close"}
        if key:
            self.headers.update({"Authorization": "Bearer " + key, "x-api-key": key})
        with closing(self.request("/v1/models")) as response:
            if response.status == 200:
                models = json.load(response)["data"]
                info = next((m for m in models if m["id"] == model), None)
                if info is None:
                    raise ValueError("EVAL_MODEL does not match a served model ID")
            elif response.status in (404, 405) and context:
                info = {}
            else:
                raise RuntimeError(f"Model discovery failed (HTTP {response.status}). "
                                   "For servers without /v1/models, set EVAL_CONTEXT.")
        self.context, self.output = limits(info, context, output)
        log(version=VERSION, model=model, context=self.context, output=self.output,
            effort=effort, task_timeout=None)

    def request(self, path, payload=None):
        cls = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.url.hostname, self.url.port, timeout=None)
        try:
            body = None if payload is None else json.dumps(payload).encode()
            conn.request("GET" if body is None else "POST", self.url.path + path, body, self.headers)
            return conn.getresponse()
        except Exception:
            conn.close()
            raise

    def send(self, payload, count_only=False):
        for effort in ([self.effort, "xhigh"] if self.effort == "max" else ["xhigh"]):
            payload["model"] = self.model
            payload["output_config"] = {**(payload.get("output_config") or {}), "effort": effort}
            payload["thinking"] = {"type": "adaptive"}
            counted = {k: v for k, v in payload.items() if k in COUNT_FIELDS}
            response = self.request("/v1/messages/count_tokens", counted)
            if response.status == 200 and not count_only:
                with closing(response):
                    used = int(json.load(response)["input_tokens"])
                if used < 0 or used >= self.context:
                    return 400, "prompt is too long for the model context"
                payload.update(SAMPLING, max_tokens=min(self.output, self.context - used))
                log(input_tokens=used, max_tokens=payload["max_tokens"], effort=effort)
                response = self.request("/v1/messages", payload)
            if response.status < 400:
                self.effort = effort
                return response
            with closing(response):
                detail = response.read().decode(errors="replace").lower()
            # Retry only an explicit validation failure, never a started stream.
            if (effort == "max" and response.status in (400, 422)
                    and "effort" in detail and ("max" in detail or "xhigh" in detail)):
                log(fallback="xhigh", status=response.status)
                continue
            return response.status, "Upstream request failed. Check model access, /count_tokens and effort."


class Relay(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/v1/messages", "/v1/messages/count_tokens"):
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                self.send_error(411)
                return
            data = json.loads(self.rfile.read(size))
            result = self.server.endpoint.send(data, path.endswith("/count_tokens"))
        except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
            log(error=type(exc).__name__)
            result = (502, "Check server connectivity and token counting")
        if isinstance(result, tuple):
            code, reason = result
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"type": "error", "error": {
                "type": "invalid_request_error", "message": reason}}).encode())
            return
        with closing(result):
            self.send_response(result.status)
            self.send_header("Content-Type", result.getheader("Content-Type", "application/json"))
            self.end_headers()
            while block := result.read1(65536):
                self.wfile.write(block)


def launch(mcp):
    Path.home().mkdir(exist_ok=True, mode=0o700)
    binary = shutil.which("claude")
    if not binary or subprocess.check_output([binary, "--version"], text=True).split()[0] != VERSION:
        raise RuntimeError(f"Install Claude Code {VERSION} in the worker image")
    api = Endpoint(os.environ["EVAL_BASE_URL"], os.environ["EVAL_MODEL"],
                   os.environ.pop("EVAL_API_KEY", ""), os.getenv("EVAL_EFFORT", "max"),
                   os.getenv("EVAL_CONTEXT"), os.getenv("EVAL_MAX_OUTPUT"))
    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as server:
        server.endpoint = api
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("EVAL_", "ANTHROPIC_"))}
        env.update(WATCHDOGS)
        env.update({k: api.model for k in (
            "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL", "ANTHROPIC_SMALL_FAST_MODEL")})
        env.update(ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.server_port}",
                   ANTHROPIC_AUTH_TOKEN="local-relay", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                   CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(api.output), LLM_MAX_OUTPUT_TOKENS=str(api.output),
                   AGENT_CONTEXT_WINDOW_TOKENS=str(api.context),
                   CLAUDE_CODE_AUTO_COMPACT_WINDOW=str(api.context),
                   CLAUDE_CODE_EXTRA_BODY=json.dumps(SAMPLING))
        args = [binary, "--verbose", "--output-format", "stream-json", "--strict-mcp-config",
                "--permission-mode", "bypassPermissions", "--effort", api.effort, "--print"]
        if mcp:
            args += ["--mcp-config", json.dumps({"mcpServers": {"blender": {
                "command": "/usr/local/bin/bw-blender-mcp", "args": []}}})]
        try:
            return subprocess.run(args, env=env, timeout=None).returncode
        finally:
            server.shutdown()


if __name__ == "__main__":
    if os.getenv("EVAL_ISOLATED_WORKER") != "1" or os.getuid() == 0:
        sys.exit("Use run.py with an isolated, non-root task container.")
    sys.exit(launch(sys.argv[1] == "blenderworld"))
