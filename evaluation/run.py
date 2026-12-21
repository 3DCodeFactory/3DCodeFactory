"""Prepare, generate and independently score a fixed downstream task list."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import blenderworld_eval
import blendergym_eval
import codebench_eval
import p3d_eval
from agent import VERSION

BENCHMARKS = {"blenderworld": blenderworld_eval, "p3d": p3d_eval,
              "3dcodebench": codebench_eval, "blendergym": blendergym_eval}
HERE = Path(__file__).resolve().parent
ENV = ("EVAL_BASE_URL", "EVAL_MODEL", "EVAL_API_KEY", "EVAL_CONTEXT",
       "EVAL_MAX_OUTPUT", "EVAL_EFFORT")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def task_list(rows, ids, limit):
    indexed = {}
    for key, item in rows:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key) or key in indexed:
            raise ValueError(f"Duplicate or invalid task ID: {key!r}")
        indexed[key] = item
    if not indexed:
        raise ValueError("Empty dataset. Check --data, --repo and --split")
    if ids and (len(set(ids)) != len(ids) or set(ids) - indexed.keys()):
        raise ValueError("Duplicate or unknown --task. Use list to check IDs.")
    selected = ids or list(indexed)
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    return {key: indexed[key] for key in selected[:limit]}


def worker_cmd(args, workspace):
    # Mount only generator-visible inputs and the worker itself. Never mount the
    # scorer, the dataset root, the Docker socket, a home directory or .env.
    uid, gid = (os.getuid(), os.getgid()) if os.getuid() else (1000, 1000)
    cmd = ["docker", "run", "--platform", "linux/amd64", "--rm", "-i", "--init", "--cap-drop=ALL",
           "--security-opt=no-new-privileges", "--user", f"{uid}:{gid}",
           "--workdir", "/workspace", "-e", "HOME=/tmp/agent-home",
           "-e", f"EVAL_CC_VERSION={VERSION}", "-e", "EVAL_ISOLATED_WORKER=1",
           "-e", "BW_BLENDER_LOG=/tmp/blender-mcp.log",
           "-e", "BW_MCP_STARTUP_TIMEOUT=inf", "--add-host=host.docker.internal:host-gateway",
           "--mount", f"type=bind,source={workspace},target=/workspace",
           "--mount", f"type=bind,source={HERE / 'agent.py'},target=/worker.py,readonly"]
    for name in ENV:
        if name in os.environ:
            cmd += ["-e", name]
    return cmd + ["--entrypoint", "python3", args.image, "/worker.py", args.benchmark]


def generate(args, key, directory):
    workspace = directory / "workspace"
    if not os.getuid():
        for p in [workspace, *workspace.rglob("*")]:
            os.chown(p, 1000, 1000, follow_symlinks=False)
    with (directory / "instruction.md").open("rb") as prompt, \
         (directory / "agent.jsonl").open("xb") as trace, \
         (directory / "runtime.log").open("xb") as log:
        proc = subprocess.run(worker_cmd(args, workspace), stdin=prompt, stdout=trace,
                              stderr=log, timeout=None)
    final = None
    with (directory / "agent.jsonl").open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "result":
                final = event
    if proc.returncode or not final or final.get("is_error") or final.get("subtype") != "success":
        raise RuntimeError(f"{key}: incomplete agent run. Inspect {directory}/runtime.log and agent.jsonl")
    for path in workspace.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Refusing a link or special file in {key}: {path}")
    expected = BENCHMARKS[args.benchmark].deliverables(key)
    missing = [n for n in expected if not (workspace / n).is_file() or not (workspace / n).stat().st_size]
    if missing:
        raise RuntimeError(f"{key}: missing {missing}")
    save(directory / "completed.json", {"id": key, "files": expected, "turns": final.get("num_turns")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", choices=BENCHMARKS)
    p.add_argument("action", choices=["list", "prepare", "run", "score"])
    p.add_argument("--repo", type=Path, required=True, help="Upstream benchmark checkout")
    p.add_argument("--data", type=Path, help="BlenderWorld data, 3DCodeBench categories or bench_data")
    p.add_argument("--out", type=Path, help="One new directory per model, benchmark and task selection")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--task", action="append", help="One ID, repeat to select multiple tasks")
    g.add_argument("--limit", type=int, help="First N tasks")
    p.add_argument("--image", help="Worker image with the exact CLI and benchmark runtime")
    p.add_argument("--split", choices=["demo", "full"], default="full", help="P3D split")
    p.add_argument("--blender", default="blender", help="Blender binary on the grading worker")
    p.add_argument("--geometry-only", action="store_true", help="P3D diagnostic without a judge")
    p.add_argument("--chamfer-only", action="store_true", help="3DCodeBench diagnostic without Uni3D")
    p.add_argument("--grader-dry-run", action="store_true", help="BlenderWorld evaluation inventory only")
    args = p.parse_args()
    for flag, bench in ((args.geometry_only, "p3d"), (args.chamfer_only, "3dcodebench"),
                        (args.grader_dry_run, "blenderworld")):
        if flag and (args.benchmark != bench or args.action != "score"):
            p.error(f"Selected scoring option applies only to {bench} score")
    if args.action != "list" and not args.out:
        p.error("specify --out")
    if args.action == "score" and (args.task or args.limit):
        p.error("score uses the recorded task list")
    if args.benchmark != "p3d" and args.data is None:
        p.error("specify --data")
    if args.action == "run" and (not os.environ.get("EVAL_MODEL") or not os.environ.get("EVAL_BASE_URL")):
        p.error("set EVAL_MODEL and EVAL_BASE_URL")
    args.repo = args.repo.resolve(strict=True)
    args.data = args.data.resolve(strict=True) if args.data else None
    args.out = args.out.resolve() if args.out else None
    args.image = args.image or f"code3d-{args.benchmark}:cc{VERSION}"
    module = BENCHMARKS[args.benchmark]
    sys.path.insert(0, str(args.repo))
    os.chdir(args.repo)
    # Some upstream packages resolve resources in the checkout, others in Python.
    if args.benchmark == "p3d" and not (args.repo / "p3dbench").is_dir():
        p.error("--repo must point to the P3D-Bench checkout")
    if args.action == "score":
        meta = json.loads((args.out / "manifest.json").read_text())
        if meta["benchmark"] != args.benchmark or meta["action"] != "run":
            p.error("choose a run directory for the same benchmark")
        ids = list(task_list(((key, None) for key in meta["tasks"]), None, None))
        incomplete = [key for key in ids if not (args.out / key / "completed.json").is_file()]
        if incomplete:
            raise RuntimeError(f"{len(incomplete)}/{len(ids)} incomplete. No subset average. See {incomplete[:5]}")
        args.split = meta["split"]
        # Every scoring attempt has its own outputs. Never reuse stale renders.
        scores = Path(tempfile.mkdtemp(dir=args.out, prefix="scores-"))
        print("Scoring", len(ids), "tasks in", scores, flush=True)
        module.score(args, meta, scores)
        return
    tasks = task_list(module.cases(args), args.task, args.limit)
    if args.action == "list":
        print("\n".join(tasks))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {"benchmark": args.benchmark, "tasks": list(tasks), "action": args.action,
            "split": args.split, "model": os.getenv("EVAL_MODEL"), "image": args.image,
            "claude_code": VERSION, "task_timeout": None, "effort": os.getenv("EVAL_EFFORT", "max")}
    save(args.out / "manifest.json", meta)
    failures = []
    for key, case in tasks.items():
        print(args.action, key, flush=True)
        folder = args.out / key
        workspace = folder / "workspace"
        workspace.mkdir(parents=True)
        prompt = module.prepare(args, key, case, workspace)
        (folder / "instruction.md").write_text(prompt)
        if args.action == "run":
            try:
                generate(args, key, folder)
            except RuntimeError as exc:
                failures.append(key)
                print(exc, file=sys.stderr)
                if len(failures) == 1 and key == next(iter(tasks)) and not (folder / "agent.jsonl").stat().st_size:
                    break
    if failures:
        save(args.out / "failed.json", failures)
        raise SystemExit(f"Run incomplete. Inspect {args.out}")


if __name__ == "__main__":
    main()
