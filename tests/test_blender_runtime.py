"""Exercise the Docker and external adapter boundaries without paid model calls."""
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from code3dfactory import adapters, docker_agent
from code3dfactory.config import load
from code3dfactory.storage import read, save


@pytest.fixture
def cfg():
    config = load(Path(__file__).resolve().parents[1] / "configs/paper.toml")
    config.runtime.docker_images["blender"] = "sha256:" + "a" * 64
    return config


@pytest.fixture
def docker(cfg, tmp_path, monkeypatch):
    cfg.runtime.backend = "docker"
    for role in ("solver", "judge"):
        monkeypatch.setenv(cfg.models[role].api_key_env, "fixture-key")
    calls = []

    def execute(argv, **kwargs):
        assert argv[0] == "docker"
        stdout = ""
        if argv[1] == "run":
            save(tmp_path / "sandbox/output/artifact/scene.blend", {})
        elif argv[-1] == "--version":
            stdout = "2.1.251 (Claude Code)"
        elif argv[1] == "exec":
            calls.append((argv, kwargs))
            stdout = '{"type":"result","subtype":"success","is_error":false,"result":"{}"}'
        return CompletedProcess(argv, 0, stdout=stdout)

    monkeypatch.setattr(docker_agent.subprocess, "run", execute)
    return calls


@pytest.mark.parametrize("bounded", [False, True])
def test_blender_solver(cfg, tmp_path, docker, bounded):
    if bounded:
        cfg.runtime.blender_solver.max_turns = 12
        cfg.runtime.blender_solver.timeout_seconds = 60
    receipt = docker_agent.run(cfg, None, "sample", {"backend": "blender"}, tmp_path, "Build")
    (argv, options), = docker
    assert receipt["mcp_enabled"] is False
    assert not (tmp_path / "sandbox/task/mcp.json").exists()
    assert "--strict-mcp-config" in argv
    assert not {"--mcp-config", "--allowedTools", "--tools", "--bare"} & set(argv)
    assert argv[argv.index("--effort") + 1] == "max"
    assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
    assert options["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "128000"
    prompt = argv[argv.index("--append-system-prompt") + 1]
    assert "bpy" in prompt and "Bash" in prompt and "Read" in prompt
    assert "mcp" not in prompt.lower()
    assert "fixture-key" not in str(argv)
    if bounded:
        assert argv[argv.index("--max-turns") + 1] == "12"
        assert options["timeout"] == 60
    else:
        assert "--max-turns" not in argv and options["timeout"] is None


@pytest.mark.parametrize("stage", ["collect", "verify"])
def test_only_judge_registers_blender_mcp(cfg, tmp_path, docker, stage):
    artifact = tmp_path / "submission"
    save(artifact / "scene.blend", {})
    docker_agent.run(cfg, None, stage, {"backend": "blender", "artifact": artifact}, tmp_path, "Inspect")
    (argv, options), = docker
    mcp = read(tmp_path / "sandbox/task/mcp.json")
    assert mcp["mcpServers"]["blender"]["command"] == cfg.runtime.blender_mcp_command
    assert argv[argv.index("--mcp-config") + 1] == "/task/mcp.json"
    assert "mcp__blender" in argv and "/artifact" in argv
    assert "mcp__blender" in argv[argv.index("--append-system-prompt") + 1]
    assert "--permission-mode" not in argv
    assert argv[argv.index("--max-turns") + 1] == "100"
    assert options["timeout"] == 7200


def test_portable_solver_uses_only_its_own_tools(cfg, tmp_path, docker):
    cfg.runtime.scaffold = "openai-tools"
    provider = Mock()
    provider.post.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
    result = docker_agent.run(cfg, provider, "sample", {"backend": "blender"}, tmp_path, "Build")
    assert result["mcp_enabled"] is False
    assert not (tmp_path / "sandbox/task/mcp.json").exists()
    prompt = provider.post.call_args.args[2]["messages"][0]["content"]
    assert "exec and view_image" in prompt and "mcp" not in prompt.lower()


def test_solver_limits_are_scoped(cfg, tmp_path, monkeypatch):
    assert cfg.runtime.solver_settings("sample", "threejs") is None
    assert not cfg.runtime.uses_blender_mcp("verify", "threejs")
    with pytest.raises(ValidationError):
        cfg.runtime.blender_solver.max_turns = 0
    cfg.runtime.commands["sample"] = ["example-solver"]
    cfg.runtime.blender_solver.timeout_seconds = 90

    def execute(argv, **kwargs):
        job = read(argv[-1])
        assert job["settings"]["runtime"]["blender_solver"]["timeout_seconds"] == kwargs["timeout"] == 90
        save(job["result_file"], {})
        return CompletedProcess(argv, 0)

    monkeypatch.setattr(adapters.subprocess, "run", execute)
    adapters.external(cfg, "sample", {"backend": "blender"}, tmp_path)
