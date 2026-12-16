import importlib.util
from pathlib import Path
import httpx
import pytest
from pydantic import ValidationError
from code3dfactory.config import load
from code3dfactory.docker_agent import build_mcp_config, parse_claude_stream, runtime_instruction_suffix
from code3dfactory.provider import Provider
from code3dfactory.storage import Ledger, read, save, reconcile
from code3dfactory.trajectory import apply_turn_loss_masks, export_sft_trajectory, segment_at_compaction

ROOT = Path(__file__).resolve().parents[1]


def test_strict_configuration_and_budget():
    cfg = load(ROOT / "configs/paper.toml")
    with pytest.raises(ValidationError):
        cfg.sampling.max_rollouts = 1
    with pytest.raises(ValidationError):
        cfg.models["solver"].extra_body = {"api_key": "forbidden"}
    with pytest.raises(ValidationError):
        type(cfg).model_validate(cfg.model_dump() | {"typo": 1})


def test_only_429_is_retried_and_routing_stays_stable(monkeypatch):
    cfg = load(ROOT / "configs/paper.toml")
    cfg.execution.request_retries = 2
    cfg.execution.retry_backoff_seconds = 0
    model = cfg.models["synthesis"]
    model.base_url = "https://fixture.invalid/v1"
    model.routing_headers = ["x-routing-key"]
    monkeypatch.setenv(model.api_key_env, "fixture-secret")
    events = []
    def handle(request):
        events.append(request)
        return httpx.Response(429 if len(events) == 1 else 200, json={"ok": True})
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs))
    provider = Provider(cfg, "task-trial")
    assert provider.post("synthesis", "/chat/completions", {})["ok"]
    assert len(events) == 2
    assert events[0].headers["x-routing-key"] == events[1].headers["x-routing-key"]
    events.clear()
    def failed(request):
        events.append(request)
        return httpx.Response(504, json={"error": "unknown execution"})
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(failed), **kwargs))
    with pytest.raises(RuntimeError, match="504"):
        provider.post("synthesis", "/chat/completions", {})
    assert len(events) == 1


def test_adopt_retained_response_without_reexecution(tmp_path):
    ledger = Ledger(tmp_path)
    def crash(directory):
        save(directory / "response.json", {"choices": [{"finish_reason": "stop", "message": {"content": '{"complete":true}'}}]})
        raise ConnectionError()
    with pytest.raises(ConnectionError):
        ledger.call("op", {"x": 1}, crash)
    reconcile(tmp_path / "op", tmp_path / "op/response.json")
    assert ledger.call("op", {"x": 1}, lambda d: pytest.fail("must not replay")) == {"complete": True}


def test_vector_guard_rejects_leakage_and_protocol_drift():
    spec = importlib.util.spec_from_file_location("vector_guard", ROOT / "scripts/vector_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    index = {"protocol": {"text": "frozen-text-v1", "image": "frozen-image-v1"}, "groups": {
        k: {"snapshot": "fixture-sha", "text": [{"id": "b1", "vector": [1, 0]}],
            "image": [{"id": "b1", "vector": [1, 0]}]} for k in [*mod.BENCHMARKS, "fewshots"]}}
    candidate = {"protocol": index["protocol"], "text_vector": [0, 1], "image_vector": [0, 1]}
    assert mod.evaluate(index, candidate, 0.9, 0.9)["passed"]
    candidate["image_vector"] = [1, 0]
    assert not mod.evaluate(index, candidate, 0.9, 0.9)["passed"]
    candidate["protocol"] = {"text": "other"}
    with pytest.raises(ValueError, match="mismatch"):
        mod.evaluate(index, candidate, 0.9, 0.9)


def test_runtime_network_and_claude_code_scaffold_settings():
    cfg = load(ROOT / "configs/paper.toml")
    assert cfg.runtime.scaffold == "claude-code"
    assert cfg.runtime.claude_code_version == "2.1.251"
    assert cfg.runtime.compact_window == 393216
    assert cfg.runtime.context_window == 1000000
    for mode in ("none", "bridge", "host"):
        cfg.runtime.network = mode
        assert cfg.runtime.network == mode
    with pytest.raises(ValidationError):
        cfg.runtime.network = "invalid"
    with pytest.raises(ValidationError):
        cfg.runtime.compact_window = cfg.runtime.context_window + 1
    mcp = build_mcp_config(cfg)
    assert mcp["mcpServers"]["blender"]["command"] == "/usr/local/bin/bw-blender-mcp"
    assert "bpy" in runtime_instruction_suffix(cfg, "blender", "sample")
    assert "mcp__blender" in runtime_instruction_suffix(cfg, "blender", "verify")
    assert "Playwright" in runtime_instruction_suffix(cfg, "threejs", "sample")
    events, terminal, text = parse_claude_stream([
        '{"type":"assistant","message":{"role":"assistant","content":"working"}}',
        '{"type":"result","subtype":"success","is_error":false,"session_id":"s1","num_turns":4,"result":"{\\"complete\\":true}"}',
    ])
    assert len(events) == 2
    assert terminal["subtype"] == "success" and terminal["is_error"] is False
    assert text == '{"complete":true}'


def test_compaction_segmentation_and_turn_loss_masking(tmp_path):
    records = [
        {"role": "system", "content": "You are a 3D coding agent."},
        {"role": "user", "content": "Build a proof press."},
        {
            "role": "assistant",
            "content": "Running initial script.",
            "tool_calls": [{"id": "c1", "function": {"name": "exec", "arguments": '{"command":"python build.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"exit_code": 1, "stderr": "Traceback (most recent call last):\\nSyntaxError: invalid syntax"}'},
        {
            "role": "assistant",
            "content": "Fixing syntax error and re-running.",
            "tool_calls": [{"id": "c2", "function": {"name": "exec", "arguments": '{"command":"python build_fixed.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "c2", "content": '{"exit_code": 0, "stdout": "ok"}'},
        {"type": "compact_boundary", "summary": "Compacted state at 384K window."},
        {
            "role": "assistant",
            "content": "Leaked tag </invoke> in text.",
        },
        {
            "role": "assistant",
            "reasoning_content": "\n".join(["Let me write. Go."] * 10),
            "content": "Spinning.",
        },
        {
            "role": "assistant",
            "content": '{"complete": true}',
        },
    ]
    traj_path = tmp_path / "trajectory.json"
    out_path = tmp_path / "sft-export.json"
    save(traj_path, records)
    report = export_sft_trajectory(traj_path, output_path=out_path, compact_window_tokens=393216, task_id="t1", backend="blender")
    assert report["segment_count"] == 2
    assert report["quarantined_segment_count"] == 0
    seg0 = report["segments"][0]["messages"]
    assert seg0[0]["loss_mask"] is True
    assert seg0[1]["loss_mask"] is True
    assert seg0[2]["loss_mask"] is True and "tool_execution_error" in seg0[2]["_turn_mask_rules"]
    assert seg0[3]["loss_mask"] is True
    assert seg0[4]["loss_mask"] is False
    seg1 = report["segments"][1]["messages"]
    assert seg1[2]["loss_mask"] is True and "protocol_leakage" in seg1[2]["_turn_mask_rules"]
    assert seg1[3]["loss_mask"] is True and "repetitive_reasoning_loop" in seg1[3]["_turn_mask_rules"]
    assert seg1[4]["loss_mask"] is False


def test_claude_code_stream_trajectory_loss_masking(tmp_path):
    events = [
        {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "Build a press."}]}},
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Trying initial bpy script."},
                    {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {"command": "blender -b -P bad.py"}},
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "is_error": True, "content": "SyntaxError: bad"}],
            },
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Fixed syntax and re-rendered."},
                    {"type": "tool_use", "id": "tu_2", "name": "Bash", "input": {"command": "blender -b -P good.py"}},
                ],
            },
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_2", "is_error": False, "content": "BUILD_DONE"}],
            },
        },
    ]
    traj = tmp_path / "cc_stream.json"
    save(traj, events)
    report = export_sft_trajectory(traj, task_id="cc1", backend="blender")
    msgs = report["segments"][0]["messages"]
    assert msgs[1]["loss_mask"] is True and "tool_execution_error" in msgs[1]["_turn_mask_rules"]
    assert msgs[3]["loss_mask"] is False

