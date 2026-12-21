"""BlenderWorld Harbor inputs, MCP and independent evaluation."""
import os
import shutil
import subprocess
import sys

from agent import VERSION, WATCHDOGS, check_version


def cases(args):
    from blenderworld.data import load_tasks
    return [(row["task_id"], row) for row in load_tasks(args.data)]


def prepare(args, key, case, workspace):
    from blenderworld.data import prepare as stage
    from blenderworld.harbor_export import _instruction
    stage(args.data, key, workspace / "inputs")
    (workspace / "exports").mkdir()
    return _instruction(case).replace("Claude Code 2.1.220", f"Claude Code {VERSION}")


def deliverables(key):
    return ["exports/final.blend"]


def grader_copy(source, dest, effort, version):
    """Apply runtime changes in an inspectable copy. Leave the checkout and rubric intact."""
    check_version(version)
    if effort not in ("max", "xhigh"):
        raise ValueError("Expected max or xhigh for EVAL_JUDGE_EFFORT")
    target = dest / "blenderworld"
    shutil.copytree(source / "blenderworld", target, ignore=shutil.ignore_patterns("__pycache__"))
    # Keep the upstream version check and record the actual binary in runtime.json.
    edits = {
        "runtime.py": [('"claude_code": "2.1.220"', f'"claude_code": "{version}"'),
                       ('timeout=30', 'timeout=None'), ('timeout=90', 'timeout=None')],
        "evaluation.py": [('timeout=60', 'timeout=None'), ('timeout=120', 'timeout=None')],
        "render_agent.py": [('timeout=5400', 'timeout=None'),
                            ('"--max-turns", "500"', f'"--effort", "{effort}"')],
        "evaluators/judge_blender_agent.py": [
            ('timeout=cfg["timeout"]', 'timeout=None'),
            ('"--max-turns", str(cfg["max_turns"])', f'"--effort", "{effort}"')],
        "evaluators/judge_blender_binary_rubrics.py": [
            ('"timeout": args.timeout', '"timeout": None'),
            ('_MEDIA_OSS_PUT_TIMEOUT = 60', '_MEDIA_OSS_PUT_TIMEOUT = None')],
    }
    for file, replacements in edits.items():
        path = target / file
        text = path.read_text()
        for old, new in replacements:
            if text.count(old) != 1:
                raise ValueError(f"Unexpected {file}. Use the pinned BlenderWorld revision.")
            text = text.replace(old, new)
        path.write_text(text)


def score(args, meta, dest):
    from blenderworld.submissions import pack_submission
    zips = dest / "submissions"
    zips.mkdir()
    for key in meta["tasks"]:
        pack_submission(args.out / key / "workspace/exports", key, zips / f"{key}.zip")
    runtime = dest / "runtime"
    # Scoring may run in a new shell on another machine.
    grader_copy(args.repo, runtime, os.getenv("EVAL_JUDGE_EFFORT", "max"), meta["claude_code"])
    cmd = [sys.executable, "-m", "blenderworld", "evaluate", "--dataset", str(args.data),
           "--submissions", str(zips), "--output", str(dest / "results"),
           "--blender-bin", args.blender]
    for key in meta["tasks"]:
        cmd.extend(["--task-id", key])
    if args.grader_dry_run:
        cmd.append("--dry-run")
    subprocess.run(cmd, cwd=runtime, check=True, timeout=None,
                   env={**os.environ, **WATCHDOGS, "PYTHONPATH": str(runtime)})
