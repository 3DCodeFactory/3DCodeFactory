"""Docker-isolated agent runtime supporting Claude Code (MCP/Playwright) and OpenAI tool loops."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid
from .provider import image_part, parse_json
from .storage import save, sha


TOOLS = [
    {"type": "function", "function": {"name": "exec", "description": "Execute a shell command INSIDE the isolated runtime. Write deliverables/evidence under /output. /task and /artifact are read-only.",
      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "view_image", "description": "Inspect a PNG/JPEG image from /output, /task or /artifact.",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}}
]


def checked_files(root):
    root = Path(root).resolve()
    files = {}
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("Artifact/evidence symlinks are not portable")
        if p.is_file():
            files[str(p.relative_to(root))] = sha(p)
    return files


def build_mcp_config(cfg):
    return {
        "mcpServers": {
            "blender": {
                "command": cfg.runtime.blender_mcp_command,
                "args": [],
                "env": {"BLENDER_MCP_DISABLE_TELEMETRY": "1"},
            }
        }
    }


def runtime_instruction_suffix(cfg, backend, stage):
    if cfg.runtime.uses_blender_mcp(stage, backend):
        return (
            "\n\nInspect the submitted /artifact/scene.blend using the `mcp__blender` tools. "
            "Query scene objects and render views without modifying the submission. "
            "Save evidence under /output."
        )
    if backend == "blender":
        if stage != "sample":
            return "\n\nUse Blender Python (`bpy`) to inspect /artifact/scene.blend and render evidence under /output."
        instructions = (
            "\n\nBuild the scene with Blender 4.2.10 LTS and Python (`bpy`). "
            "Save a reproducible script, reopen the saved scene.blend, and check its rendered preview."
        )
        if cfg.runtime.scaffold == "claude-code":
            instructions += (
                " Write and edit scripts with Write and Edit, run them with Bash "
                "(`blender -b -P build.py`), and inspect rendered images with Read."
            )
        return instructions
    return (
        f"\n\nPreinstalled rendering tools: read {cfg.runtime.threejs_tools_doc}. "
        "Three.js r180, Node.js v22.17.0, Playwright 1.64.1, and headless Chromium are installed; "
        "use the provided paths and screenshot/interaction helpers directly. No browser installation is needed."
    )


def parse_claude_stream(lines):
    events = []
    terminal = None
    result_text = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        events.append(event)
        if event.get("type") == "result":
            terminal = {k: event.get(k) for k in ("type", "subtype", "is_error", "session_id", "num_turns")}
            result_text = event.get("result")
    return events, terminal, result_text


def _run_claude_code(cfg, model, name, stage, backend, task, directory, prompt):
    ver = subprocess.run(
        ["docker", "exec", name, "claude", "--version"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if ver.returncode or cfg.runtime.claude_code_version not in (ver.stdout or "").split():
        raise RuntimeError(f"Requested claude-code version {cfg.runtime.claude_code_version} unavailable in container")
    key = model.key()
    env_map = {
        "ANTHROPIC_BASE_URL": model.base_url.rstrip("/"),
        "ANTHROPIC_API_KEY": key,
        "ANTHROPIC_AUTH_TOKEN": key,
        "ANTHROPIC_MODEL": model.model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model.model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model.model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model.model,
        "CLAUDE_CODE_SUBAGENT_MODEL": model.model,
        "AGENT_CONTEXT_WINDOW_TOKENS": str(cfg.runtime.context_window),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(cfg.runtime.compact_window),
        "LLM_MAX_OUTPUT_TOKENS": str(model.max_tokens),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    solver = cfg.runtime.solver_settings(stage, backend)
    if solver:
        env_map["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(model.max_tokens)
    env_flags = []
    for k in env_map:
        env_flags.extend(["-e", k])
    system_prompt = (
        prompt
        + runtime_instruction_suffix(cfg, backend, stage)
        + "\nRead /task/input.json. Deliver all files under /output. "
        "True 3D geometry and self-contained offline deliverables are mandatory. "
        "Return ONLY the required JSON when finished."
    )
    max_turns = solver.max_turns if solver else cfg.runtime.agent_max_turns
    timeout = solver.timeout_seconds if solver else cfg.runtime.timeout_seconds
    flags = []
    if backend == "blender":
        # Ignore any MCP servers inherited from the container image.
        flags.append("--strict-mcp-config")
    if solver:
        flags += ["--effort", solver.effort, "--permission-mode", solver.permission_mode]
    else:
        flags.append("--bare")
    if not solver or solver.permission_mode == "default":
        allowed = ["Read", "Write", "Edit", "Bash"]
        if cfg.runtime.uses_blender_mcp(stage, backend):
            flags += ["--mcp-config", "/task/mcp.json"]
            allowed.append("mcp__blender")
        flags += ["--allowedTools", *allowed]
    if max_turns is not None:
        flags += ["--max-turns", str(max_turns)]
    add_dirs = ["/output", "/task"]
    if stage in {"collect", "verify"}:
        add_dirs.append("/artifact")
    cmd = [
        "docker", "exec", *env_flags, name,
        "claude",
        "-p", json.dumps(task, ensure_ascii=False),
        "--model", model.model,
        *flags,
        "--add-dir", *add_dirs,
        "--output-format", "stream-json", "--verbose",
        "--append-system-prompt", system_prompt,
    ]
    completed = subprocess.run(
        cmd, env={**os.environ, **env_map}, capture_output=True, text=True,
        timeout=timeout, check=False,
    )
    stream_path = directory / "claude-code.jsonl"
    stream_path.write_text(completed.stdout or "")
    events, terminal, result_text = parse_claude_stream((completed.stdout or "").splitlines())
    save(directory / "trajectory.json", events)
    if completed.returncode or not terminal or terminal.get("subtype") != "success" or terminal.get("is_error") is not False:
        raise RuntimeError("Claude Code execution incomplete or terminated with error")
    return parse_json(result_text) if result_text else {"complete": True}, terminal


def _run_openai_tools(cfg, provider, role, model, name, stage, backend, task, directory, prompt):
    system_content = (
        prompt
        + runtime_instruction_suffix(cfg, backend, stage)
        + "\nUse exec and view_image tools. Read /task/input.json. "
        "Return ONLY the required JSON when finished. Deliver all files under /output. "
        "True 3D geometry and offline deliverables are mandatory."
    )
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": json.dumps(task, ensure_ascii=False)},
    ]
    log = []
    try:
        for turn in range(cfg.runtime.agent_max_turns):
            response = provider.post(
                role, "/chat/completions",
                dict(model=model.model, temperature=model.temperature, top_p=model.top_p,
                     max_tokens=model.max_tokens, tools=TOOLS, messages=messages, **model.extra_body),
            )
            choice = response["choices"][0]
            msg = choice["message"]
            save(directory / f"turn-{turn:03d}.json", response)
            log.append(msg)
            if choice.get("finish_reason") == "stop" and not msg.get("tool_calls"):
                result = parse_json(msg["content"])
                break
            if choice.get("finish_reason") != "tool_calls" or not msg.get("tool_calls"):
                raise ValueError("Malformed/incomplete agent response")
            calls = []
            for call in msg["tool_calls"]:
                args = json.loads(call["function"]["arguments"])
                function = call["function"]["name"]
                required = "command" if function == "exec" else "path"
                if function not in {"exec", "view_image"} or set(args) != {required} or not isinstance(args[required], str):
                    raise ValueError("Invalid tool-call schema")
                calls.append((call, function, args))
            messages.append(msg)
            pending_images = []
            for call, function, args in calls:
                if function == "exec":
                    try:
                        p = subprocess.run(
                            ["docker", "exec", name, "sh", "-lc", args["command"]],
                            capture_output=True, timeout=cfg.runtime.tool_timeout_seconds,
                        )
                        observation = {
                            "exit_code": p.returncode,
                            "stdout": p.stdout.decode(errors="replace")[:cfg.runtime.tool_output_chars],
                            "stderr": p.stderr.decode(errors="replace")[:cfg.runtime.tool_output_chars],
                        }
                    except subprocess.TimeoutExpired:
                        raise RuntimeError("Container command timed out; runtime held, no automatic replay") from None
                else:
                    path = args["path"]
                    script = (
                        "import pathlib,sys,base64;"
                        "p=pathlib.Path(sys.argv[1]).resolve();"
                        "assert any(p.is_relative_to(pathlib.Path(x)) for x in ['/output','/task','/artifact']);"
                        "assert p.stat().st_size<int(sys.argv[2]);"
                        "print(base64.b64encode(p.read_bytes()).decode())"
                    )
                    p = subprocess.run(
                        ["docker", "exec", name, "python3", "-c", script, path, str(cfg.runtime.max_image_bytes)],
                        capture_output=True, timeout=cfg.runtime.tool_timeout_seconds, check=True,
                    )
                    data = base64.b64decode(p.stdout.strip(), validate=True)
                    local = directory / f"observed-{turn:03d}-{len(pending_images)}.png"
                    local.write_bytes(data)
                    pending_images.append(local)
                    observation = {"image_file": str(local), "sha256": sha(local)}
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(observation)})
                log.append({"tool": function, "arguments": args, "observation": observation})
            if pending_images:
                messages.append({"role": "user", "content": [image_part(p) for p in pending_images]})
        else:
            raise RuntimeError("Agent turn budget exhausted; no complete submission")
    finally:
        save(directory / "trajectory.json", log)
    return result, None


def run(cfg, provider, stage, payload, directory, prompt):
    backend = payload["backend"]
    image = cfg.runtime.docker_images.get(backend)
    if not image:
        raise ValueError(f"Configure runtime.docker_images.{backend} with an immutable image ID/digest")
    if "@sha256:" not in image and not image.startswith("sha256:"):
        raise ValueError("Use a pinned Docker image digest or image ID")
    role = "solver" if stage == "sample" else "judge"
    model = cfg.models[role]
    sandbox = directory / "sandbox"
    output = sandbox / "output"
    taskroot = sandbox / "task"
    output.mkdir(parents=True)
    taskroot.mkdir()
    task = dict(payload)
    ref = task.pop("reference", None)
    if ref:
        localref = taskroot / ("reference" + Path(ref).suffix)
        shutil.copyfile(ref, localref)
        task["reference"] = "/task/" + localref.name
    artifact = task.pop("artifact", None)
    before = checked_files(artifact) if artifact else None
    save(taskroot / "input.json", task)
    mcp_enabled = cfg.runtime.uses_blender_mcp(stage, backend)
    if mcp_enabled:
        save(taskroot / "mcp.json", build_mcp_config(cfg))
    name = "code3d-" + uuid.uuid4().hex
    argv = [
        "docker", "run", "--detach", "--name", name,
        "--network", cfg.runtime.network,
        "--mount", f"type=bind,source={taskroot},target=/task,readonly",
        "--mount", f"type=bind,source={output},target=/output",
        "--workdir", "/output",
    ]
    if artifact:
        argv += ["--mount", f"type=bind,source={Path(artifact).resolve()},target=/artifact,readonly"]
    argv += ["--entrypoint", "sh", image, "-c", "while :; do sleep 3600; done"]
    subprocess.run(argv, check=True, stdout=subprocess.DEVNULL, timeout=120)
    try:
        if cfg.runtime.scaffold == "claude-code":
            result, terminal = _run_claude_code(cfg, model, name, stage, backend, task, directory, prompt)
            harness_label = f"claude-code-{cfg.runtime.claude_code_version}"
        else:
            result, terminal = _run_openai_tools(cfg, provider, role, model, name, stage, backend, task, directory, prompt)
            harness_label = "portable-openai-tools-docker"
    finally:
        subprocess.run(["docker", "rm", "--force", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    if before is not None and before != checked_files(artifact):
        raise ValueError("Original artifact changed during verification")
    if stage == "sample":
        art = output / "artifact"
        expected = "scene.blend" if backend == "blender" else "index.html"
        if not (art / expected).is_file() or not (art / expected).stat().st_size:
            raise ValueError(f"Missing artifact/{expected}")
        receipt = {
            "artifact": str(art),
            "trajectory": str(directory / "trajectory.json"),
            "files": checked_files(art),
            "harness": harness_label,
            "claude_code_version": cfg.runtime.claude_code_version if cfg.runtime.scaffold == "claude-code" else None,
            "compact_window_tokens": cfg.runtime.compact_window,
            "context_window_tokens": cfg.runtime.context_window,
            "mcp_enabled": mcp_enabled,
            "model": model.model,
            "network": cfg.runtime.network,
        }
        if terminal is not None:
            receipt["native_terminal"] = terminal
        return receipt

    def translate(value, path_hint=False):
        if isinstance(value, dict):
            return {k: translate(v, path_hint=(k in {"file", "evidence_files"})) for k, v in value.items()}
        if isinstance(value, list):
            return [translate(v, path_hint=path_hint) for v in value]
        if isinstance(value, str):
            if value.startswith("/output/"):
                return "sandbox/output/" + value[len("/output/"):]
            if path_hint and value and not value.startswith("/") and ".." not in Path(value).parts:
                rel = value.lstrip("./")
                if not (directory / rel).is_file() and (output / rel).is_file():
                    return "sandbox/output/" + rel
        return value

    return translate(result)
