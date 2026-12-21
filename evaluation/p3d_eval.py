"""P3D-Bench image-to-3D / Three.js, with a separate reference and grader."""
import json
import shutil

PREVIEW = """from pathlib import Path
from p3dbench.compile import exporter
from p3dbench.render.occ import render_multiview

exporter._THREEJS_TIMEOUT_S = None
result = exporter.compile_code(Path("scene.js").read_text(), "threejs", Path("compiled"))
print(result.to_dict())
if result.stl:
    views = render_multiview(result.stl, Path("preview"), n_views=4)
    if len(views) != 4:
        raise RuntimeError("Check the EGL renderer before continuing")
    print(views)
"""


def cases(args):
    from p3dbench.data.loader import load_cases
    return [(rc.id, rc) for rc in load_cases("image-to-3d", args.split)]


def prepare(args, key, case, workspace):
    from p3dbench.registry import resolve_format, resolve_task
    prompt = resolve_task("image-to-3d").build_prompt(
        resolve_format("threejs"), case.case, [str(p) for p in case.image_paths])
    shutil.copyfile(prompt.images[0], workspace / "reference.png")
    (workspace / "contract.md").write_text(prompt.system + "\n\n" + prompt.user)
    (workspace / "preview.py").write_text(PREVIEW)
    return """Reconstruct the object in reference.png. Read the image and contract.md.
Create scene.js with only the requested geometry JavaScript. THREE, scene, camera,
renderer and controls are supplied by the evaluator. Do not load external assets,
use the reference as a plane, or add a DOM or animation loop. Run python3 preview.py,
inspect the views in preview/, and refine the geometry. Deliver scene.js in /workspace.
"""


def deliverables(key):
    return ["scene.js"]


def score(args, meta, dest):
    from p3dbench import pipeline
    from p3dbench.compile import exporter
    from p3dbench.registry import resolve_format, resolve_task
    from p3dbench.utils import write_jsonl, read_jsonl
    from p3dbench.metrics.base import bucket_score_for_case
    from p3dbench.render import blender
    blender.DEFAULT_BLENDER_TIMEOUT = None
    exporter._THREEJS_TIMEOUT_S = None
    by_id = dict(cases(args))
    rows = []
    for key in meta["tasks"]:
        rc = by_id[key]
        bundle = resolve_task("image-to-3d").build_prompt(
            resolve_format("threejs"), rc.case, [str(p) for p in rc.image_paths])
        code = (args.out / key / "workspace/scene.js").read_text()
        rows.append(dict(id=key, task="image-to-3d", format="threejs", model=meta["model"],
                         split=args.split, text_mode="parametric", case=rc.case.to_dict(),
                         prompt=vars(bundle), raw_text=code, code=code, usage={}, error=None,
                         llm_failed=False, attempts=1, attempt_history=[]))
    pred, compiled = dest / "predictions.jsonl", dest / "compiled.jsonl"
    metrics, summary = dest / "metrics.jsonl", dest / "summary.json"
    write_jsonl(pred, rows)
    pipeline.compile_predictions(pred, out=compiled, work_dir=dest / "compiled")
    # The pinned visual judge sets its own short HTTP deadline. Scope this
    # override to the separate scoring process and preserve API retry behavior.
    from unittest.mock import patch
    from p3dbench.models.base import ModelClient
    resolve = ModelClient._resolve

    def without_timeout(client, temperature, max_tokens, timeout):
        temperature, max_tokens, _ = resolve(client, temperature, max_tokens, timeout)
        return temperature, max_tokens, None

    with patch.object(ModelClient, "_resolve", without_timeout):
        pipeline.score(compiled, "geometry" if args.geometry_only else "all",
                       out=metrics, work_dir=dest / "metrics")
    needed = {"geometry"} if args.geometry_only else {"geometry", "judge"}
    measured = list(read_jsonl(metrics))
    if [x["id"] for x in measured] != list(meta["tasks"]):
        raise RuntimeError("P3D task mismatch")
    for row in measured:
        values = bucket_score_for_case(row["task"], row["raw_metrics"], row["valid"])
        if any(values.get(k) is None for k in needed):
            raise RuntimeError(f"Missing metric for {row['id']}. Check rendering and judge credentials.")
    pipeline.summarize(metrics, out=summary)
    group = json.loads(summary.read_text())["groups"][0]
    if not needed <= group["buckets"].keys():
        raise RuntimeError("Incomplete P3D metrics. Check geometry dependencies and judge configuration.")
    print(summary.read_text())
