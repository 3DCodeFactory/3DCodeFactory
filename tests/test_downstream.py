"""Small offline checks for the downstream runners."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / "evaluation"
sys.path.insert(0, str(HERE))
import agent
import blendergym_eval
import blenderworld_eval
import codebench_eval
import run


class Response(io.BytesIO):
    def __init__(self, obj, status=200):
        super().__init__(json.dumps(obj).encode())
        self.status = status


def test_max_remaining_context_and_effort_fallback(monkeypatch):
    attempts = []

    def request(self, path, body=None):
        if path == "/v1/models":
            return Response({"data": [{"id": "test", "max_model_len": 393216}]})
        if path == "/v1/messages/count_tokens":
            assert body["messages"] and body["tools"]
            return Response({"input_tokens": 125000})
        attempts.append(json.loads(json.dumps(body)))
        if len(attempts) == 1:
            return Response({"message": "unsupported effort max, use xhigh"}, 422)
        return Response({"ok": True})

    monkeypatch.setattr(agent.Endpoint, "request", request)
    endpoint = agent.Endpoint("http://localhost", "test")
    for _ in range(2):
        response = endpoint.send({"model": "alias", "max_tokens": 8192,
                                  "tools": [{"name": "Bash"}], "messages": [{"role": "user"}]})
        assert json.load(response)["ok"]
    assert [x["output_config"]["effort"] for x in attempts] == ["max", "xhigh", "xhigh"]
    assert all(x["max_tokens"] == 268216 and x["model"] == "test" for x in attempts)


def test_output_ceiling():
    assert agent.limits({"max_model_len": 262144, "max_output_tokens": 65536}) == (262144, 65536)
    assert agent.limits({}, 393216, None) == (393216, 393216)
    assert agent.limits({"max_model_len": 262144}, 393216, 128000) == (262144, 128000)
    with pytest.raises(ValueError):
        agent.limits({})


def test_full_context_does_not_call_model(monkeypatch):
    def request(self, path, body=None):
        if path == "/v1/models":
            return Response({"data": [{"id": "test", "max_model_len": 100}]})
        assert path == "/v1/messages/count_tokens"
        return Response({"input_tokens": 100})
    monkeypatch.setattr(agent.Endpoint, "request", request)
    assert agent.Endpoint("http://localhost", "test").send({})[0] == 400


def test_unrelated_api_error_never_resamples(monkeypatch):
    def request(self, path, body=None):
        if path == "/v1/models":
            return Response({"data": [{"id": "test", "max_model_len": 100}]})
        if path == "/v1/messages/count_tokens":
            return Response({"input_tokens": 20})
        assert body["output_config"]["effort"] == "max"
        return Response({"message": "bad image"}, 400)
    monkeypatch.setattr(agent.Endpoint, "request", request)
    assert agent.Endpoint("http://localhost", "test").send({})[0] == 400


@pytest.mark.parametrize("version", ["2.1.251", "2.1.220"])
@pytest.mark.parametrize("mcp", [True, False])
def test_client_flags_and_no_task_timeout(monkeypatch, tmp_path, mcp, version):
    monkeypatch.setattr(agent, "VERSION", version)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("EVAL_MODEL", "test")
    monkeypatch.setenv("EVAL_BASE_URL", "http://localhost")
    monkeypatch.setattr(agent.shutil, "which", lambda _: "claude")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: version + " (Claude Code)")
    monkeypatch.setattr(agent, "Endpoint", lambda *a: SimpleNamespace(
        context=393216, output=393216, model="test", effort="max"))

    def execute(cmd, *, env, timeout):
        assert timeout is None and "--max-turns" not in cmd
        assert "--strict-mcp-config" in cmd
        assert ("--mcp-config" in cmd) == mcp
        assert cmd[cmd.index("--effort") + 1] == "max"
        assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "393216"
        assert env["CLAUDE_ENABLE_STREAM_WATCHDOG"] == "0"
        assert "EVAL_API_KEY" not in env
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", execute)
    assert agent.launch(mcp) == 0


def test_worker_only_mounts_workspace_and_launcher(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_API_KEY", "TEST_VALUE_MUST_STAY_OUT_OF_ARGV")
    cmd = run.worker_cmd(SimpleNamespace(image="test", benchmark="blendergym"), tmp_path)
    assert "TEST_VALUE_MUST_STAY_OUT_OF_ARGV" not in str(cmd)
    assert cmd.count("--mount") == 2
    assert f"EVAL_CC_VERSION={agent.VERSION}" in cmd
    assert "--user" in cmd and "--rm" in cmd
    assert cmd[-1] == "blendergym"


@pytest.mark.parametrize("requested,expected", [(None, "2.1.251"), ("2.1.220", "2.1.220")])
def test_version_selected_before_build_and_run(tmp_path, requested, expected):
    env = os.environ.copy()
    env.pop("EVAL_CC_VERSION", None)
    if requested:
        env["EVAL_CC_VERSION"] = requested
    script = """
from pathlib import Path
import build, run, sys
from types import SimpleNamespace
out = Path(sys.argv[1])
recipe = build.recipe('3dcodebench', out, None, out)
print(recipe)
print(run.worker_cmd(SimpleNamespace(image='test', benchmark='3dcodebench'), out))
"""
    output = subprocess.check_output([sys.executable, "-c", script, str(tmp_path)],
                                     env=env, cwd=HERE, text=True)
    assert f"claude-code@{expected}" in output
    assert f"EVAL_CC_VERSION={expected}" in output


def test_reject_unpinned_version():
    with pytest.raises(ValueError, match="EVAL_CC_VERSION"):
        agent.check_version("latest")


def test_blenderworld_grader_uses_recorded_version(tmp_path, monkeypatch):
    from types import ModuleType
    submissions = ModuleType("blenderworld.submissions")
    submissions.pack_submission = lambda *args: None
    monkeypatch.setitem(sys.modules, "blenderworld.submissions", submissions)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    seen = []
    monkeypatch.setattr(blenderworld_eval, "grader_copy",
                        lambda src, dest, effort, version: seen.append(version))
    args = SimpleNamespace(repo=tmp_path, data=tmp_path, blender="blender", grader_dry_run=True)
    monkeypatch.setattr(blenderworld_eval, "VERSION", "2.1.251")
    blenderworld_eval.score(args, {"tasks": [], "claude_code": "2.1.220"}, tmp_path)
    assert seen == ["2.1.220"]


def test_3dcodebench_prompt(tmp_path):
    script = tmp_path / "tasks/coding_agent/run_claude_agent.sh"
    script.parent.mkdir(parents=True)
    script.write_text('cat > "$PROMPT_FILE" <<EOF\n$INST $WORK_DIR $BLENDER $DESC\nHard time budget: 600s\nEOF\n')
    (tmp_path / "prompt_description.txt").write_text("chair")
    prompt = codebench_eval.prepare(SimpleNamespace(repo=tmp_path), "Chair_seed0", tmp_path, tmp_path)
    assert prompt.strip() == "Chair_seed0 /workspace blender chair"
    assert codebench_eval.deliverables("Chair_seed0") == ["Chair_seed0.py", ".agent_done"]


def test_gym_keeps_goal_private(tmp_path):
    case = tmp_path / "geometry1"
    views = case / "renders/goal"
    views.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in ("blender_file.blend", "start.py", "goal.py"):
        (case / name).write_text(name)
    for name in ("render1.png", "render2.png"):
        (views / name).write_text(name)
    (tmp_path / "pipeline_render_script.py").write_text("pass")
    blendergym_eval.prepare(SimpleNamespace(data=tmp_path), case.name, case, workspace)
    assert (workspace / "solution.py").read_text() == "start.py"
    assert not (workspace / "goal.py").exists()
    assert len(list(workspace.glob("target_view*.png"))) == 2


def test_no_unrequested_or_duplicate_tasks():
    cases = [("bw_0001", 1), ("bw_0002", 2)]
    assert run.task_list(cases, ["bw_0002"], None) == {"bw_0002": 2}
    for ids in (["unknown"], ["bw_0001"] * 2):
        with pytest.raises(ValueError):
            run.task_list(cases, ids, None)
    with pytest.raises(ValueError):
        run.task_list([("../case", 1)], None, None)
