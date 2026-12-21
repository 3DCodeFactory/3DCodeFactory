"""BlenderGym starter script editing with all available target views."""
import json
import re
import shutil
import subprocess
import sys
from statistics import mean


def cases(args):
    for path in sorted(args.data.iterdir()):
        if path.is_dir() and re.fullmatch(r"(geometry|material|lighting|placement|blendshape)\d+", path.name):
            yield path.name, path


def prepare(args, key, case, workspace):
    shutil.copyfile(case / "blender_file.blend", workspace / "base.blend")
    shutil.copyfile(case / "start.py", workspace / "solution.py")
    views = sorted((case / "renders/goal").glob("render*.png"))
    if not views:
        raise FileNotFoundError(f"Missing target views for {key}")
    for i, image in enumerate(views, 1):
        shutil.copyfile(image, workspace / f"target_view{i}.png")
    renderer = (args.data / "pipeline_render_script.py").read_text()
    renderer = renderer.replace("compute_device_type = 'CUDA'", "compute_device_type = 'NONE'")
    renderer = renderer.replace("cycles.device = 'GPU'", "cycles.device = 'CPU'")
    renderer = renderer.replace("        exec(code)", "        exec(code)\n        bpy.context.scene.cycles.device = 'CPU'")
    (workspace / "render.py").write_text(renderer)
    return """Edit /workspace/solution.py to match all target_view*.png images of the
same target. Keep the supplied scene, cameras and task semantics. Do not use image
planes to replace the scene. Render using Blender 3.6 with Infinigen:
mkdir -p preview
blender --background /workspace/base.blend --python /workspace/render.py -- /workspace/solution.py /workspace/preview
Inspect preview/render*.png, compare with the targets and refine solution.py.
"""


def deliverables(key):
    return ["solution.py"]


def score(args, meta, dest):
    if args.data != (args.repo / "bench_data").resolve():
        raise ValueError("The upstream evaluator expects --data <repo>/bench_data")
    records = {}
    for key in meta["tasks"]:
        case = args.data / key
        script = str(args.out / key / "workspace/solution.py")
        group = key.rstrip("0123456789")
        records.setdefault(group, {})[key] = {
            "blender_file_path": str(case / "blender_file.blend"),
            "start_script_path": str(case / "start.py"), "goal_script_path": str(case / "goal.py"),
            "proposal_edits_paths": [script], "selected_edit_path": script}
    inputs = dest / "inference.json"
    inputs.write_text(json.dumps(records, indent=2))
    subprocess.run([sys.executable, "evaluation.py", "--inference_metadata_saved_path", str(inputs),
                    "--eval_render_save_dir", str(dest), "--infinigen_installation_path", args.blender],
                   check=True, timeout=None)
    # Only score the agent's edit. The upstream "best" may include start or goal.
    rows = {}
    for key in meta["tasks"]:
        values = json.loads((dest / key / "scores.json").read_text())["solution"]
        rows[key] = {"PL": values["avg_pl"], "N-CLIP": values["avg_n_clip"]}
    summary = {"n": len(rows), "raw": rows, "mean_x1000": {
        k: 1000 * mean(v[k] for v in rows.values()) for k in ("PL", "N-CLIP")}}
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary["mean_x1000"])
