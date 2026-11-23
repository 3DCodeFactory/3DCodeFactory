import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
from pathlib import Path
import sys
from .config import load
from .config import Config
from .storage import hash_value, save, reconcile
from .trajectory import export_sft_trajectory
from .workflow import Workflow


def seeds(path):
    path = Path(path).resolve()
    result = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        seed = json.loads(line)
        if seed.get("reference"):
            seed["reference"] = str((path.parent / seed["reference"]).resolve())
        result.append(seed)
    if len({x["id"] for x in result}) != len(result):
        raise ValueError("Duplicate seed IDs")
    return result


def preflight(cfg, data, synthesis_only):
    roles = {"synthesis"}
    if any(not seed.get("reference") for seed in data):
        roles.add("image")
    if not synthesis_only:
        roles |= {"solver", "judge"}
    for role in sorted(roles):
        m = cfg.models[role]
        if not m.base_url.startswith(("https://", "http://")):
            raise ValueError(f"Configure models.{role}.base_url")
        m.key()  
    stages = {"decontaminate"}
    if not synthesis_only and cfg.runtime.backend == "command":
        stages |= {"sample", "collect", "verify"}
    for stage in stages:
        argv = cfg.runtime.commands.get(stage)
        if not argv or not all(isinstance(x, str) and x for x in argv):
            raise ValueError(f"Configure runtime.commands.{stage}")
        if not shutil.which(argv[0]):
            raise ValueError(f"Executable unavailable for runtime.commands.{stage}")
    if not synthesis_only and cfg.runtime.backend == "docker":
        for seed in data:
            value = cfg.runtime.docker_images.get(seed["backend"], "")
            if "@sha256:" not in value and not value.startswith("sha256:"):
                raise ValueError("Docker runtime image must be pinned by digest")
    for pid in ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08-A", "P08-B", "P09", "P10", "P11"]:
        if not (Path(cfg.assets) / "prompts" / (pid + ".txt")).is_file():
            raise ValueError(f"Missing prompt {pid}")


def main():
    p = argparse.ArgumentParser(description="Paper-grounded task synthesis and independent rollout collection")
    sub = p.add_subparsers(dest="command", required=True)
    schema = sub.add_parser("schema")
    recovery = sub.add_parser("reconcile")
    recovery.add_argument("--operation", required=True)
    recovery.add_argument("--response", required=True)
    exporter = sub.add_parser("export")
    exporter.add_argument("--trajectory", required=True)
    exporter.add_argument("--output", required=True)
    exporter.add_argument("--config", default="configs/paper.toml")
    exporter.add_argument("--task-id", default=None)
    exporter.add_argument("--backend", choices=["blender", "threejs"], default=None)
    for name in ("validate", "run", "graph", "config"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", default="configs/paper.toml")
        if name in {"validate", "run"}:
            cmd.add_argument("--seeds", required=True)
            cmd.add_argument("--synthesis-only", action="store_true")
        if name == "run":
            cmd.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "schema":
        print(json.dumps(Config.model_json_schema(), ensure_ascii=False, indent=2))
        return
    if args.command == "reconcile":
        reconcile(args.operation, args.response)
        print("Retained response adopted. Resume the original command to validate downstream contracts.")
        return
    cfg = load(args.config)
    if args.command == "export":
        report = export_sft_trajectory(
            args.trajectory,
            output_path=args.output,
            compact_window_tokens=cfg.runtime.compact_window,
            task_id=args.task_id,
            backend=args.backend,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "segments"}, ensure_ascii=False, indent=2))
        return
    if args.command == "config":
        print(json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2))
        return
    if args.command == "graph":
        w = Workflow(cfg, {"id": "graph", "text": "graph", "backend": "threejs"}, Path("runs/graph"))
        print(w.graph().get_graph().draw_mermaid())
        return
    data = seeds(args.seeds)
    try:
        preflight(cfg, data, args.synthesis_only)
    except (ValueError, KeyError, OSError) as e:
        print(f"Preflight: {e}", file=sys.stderr)
        sys.exit(2)
    if args.command == "validate":
        print(f"Configuration and local prerequisites valid for {len(data)} seeds; no API requests sent.")
        return
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def execute(seed):
        directory = out / hash_value(seed["id"])[:16]
        try:
            state = Workflow(cfg, seed, directory, synthesis_only=args.synthesis_only).run()
            return {"id": seed["id"], "status": state["status"], "run": str(directory)}
        except Exception as e:
            
            return {"id": seed["id"], "status": "needs_recovery", "error_type": type(e).__name__, "run": str(directory)}

    with ThreadPoolExecutor(max_workers=cfg.execution.concurrency) as pool:
        results = list(pool.map(execute, data))
    save(out / "batch.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if any(x["status"] == "needs_recovery" for x in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
