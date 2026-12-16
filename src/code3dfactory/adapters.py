"""Command adapter boundary. Solver jobs never contain rubric or judge state."""
import os
from pathlib import Path
import subprocess
from .storage import save, read, sha


def external(cfg, stage, payload, directory):
    argv = cfg.runtime.commands.get(stage)
    if not argv:
        raise ValueError(f"Configure runtime.commands.{stage} (argv array, no shell)")
    job = directory / "job.json"
    result = directory / "adapter-result.json"
    solver = cfg.runtime.solver_settings(stage, payload.get("backend"))
    timeout = solver.timeout_seconds if solver else cfg.runtime.timeout_seconds
    save(job, {"schema_version": 1, "stage": stage, "input": payload,
               "settings": {"models": {k: v.model_dump() for k, v in cfg.models.items()}, "runtime": cfg.runtime.model_dump()},
               "output_dir": str(directory), "result_file": str(result)})
    
    with (directory / "adapter.log").open("wb") as log:
        completed = subprocess.run([*argv, "--job", str(job)], stdout=log, stderr=log,
                                   timeout=timeout, check=False)
    if completed.returncode:
        raise RuntimeError(f"{stage} adapter exited {completed.returncode}; reconcile existing operation")
    return read(result)


def evidence_files(report, root):
    """All declared evidence must resolve to files inside the adapter output directory."""
    root = Path(root).resolve()
    for key, value in report.items():
        if key == "evidence_files":
            for name in value:
                file = (root / name).resolve()
                if not file.is_relative_to(root) or not file.is_file():
                    raise ValueError("Evidence file missing or escapes output root")
        elif isinstance(value, dict):
            evidence_files(value, root)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    evidence_files(item, root)
