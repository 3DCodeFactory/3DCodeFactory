"""3DCodeBench, text to a procedural mesh with Blender 5.0."""
import json
import shutil
import subprocess
import sys


def cases(args):
    for path in sorted(args.data.glob("*_seed0")):
        if path.is_dir():
            yield path.name, path


def prepare(args, key, case, workspace):
    source = (args.repo / "tasks/coding_agent/run_claude_agent.sh").read_text()
    prompt = source.split('cat > "$PROMPT_FILE" <<EOF\n', 1)[1].split("\nEOF", 1)[0]
    # Do not tell the model to stop at the upstream shell's 600-second budget.
    prompt = prompt.split("Hard time budget:")[0].replace(r"\`", "`")
    prompt = prompt.replace("$WORK_DIR", "/workspace").replace("$BLENDER", "blender")
    prompt = prompt.replace("$INST", key)
    if "$DESC" not in prompt or "TIME_LIMIT" in prompt:
        raise ValueError("Unsupported 3DCodeBench prompt revision")
    return prompt.replace("$DESC", (case / "prompt_description.txt").read_text().strip())


def deliverables(key):
    return [f"{key}.py", ".agent_done"]


def mesh(args, source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([args.blender, "--background", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(args.repo / "core/export_glb.py"), "--", "--blender-export",
                    "--script", str(source), "--out-glb", str(output),
                    "--log-path", str(output.with_suffix(".log.json"))], check=True, timeout=None)
    if not output.is_file():
        raise RuntimeError(f"GLB export failed. Inspect {output.with_suffix('.log.json')}")


def score(args, meta, dest):
    refs = dest / "reference"
    for key in meta["tasks"]:
        name = f"{key}.glb"
        ref = refs / key / "glb" / name
        original = args.data / key
        existing = next((p for p in [original / "glb" / name, original / name] if p.is_file()), None)
        if existing:
            ref.parent.mkdir(parents=True)
            shutil.copyfile(existing, ref)
        else:
            mesh(args, original / f"{key}.py", ref)
        mesh(args, args.out / key / "workspace" / f"{key}.py", dest / "agent" / key / "glb" / name)
    common = ["--model", "agent", "--results-root", str(dest), "--data-root", str(refs)]
    metrics = dest / "agent/_metrics"
    subprocess.run([sys.executable, "metrics/shape_chamfer.py", *common], check=True, timeout=None)
    cd = json.loads((metrics / "shape_chamfer.json").read_text())
    if cd["n_ok"] != len(meta["tasks"]):
        raise RuntimeError("Check invalid meshes in shape_chamfer.json before aggregating")
    result = {"n": cd["n_ok"], "CD_x100": 100 * cd["cd_yawmin"]["conditional_mean"]}
    if not args.chamfer_only:
        subprocess.run([sys.executable, "metrics/shape_uni3d.py", *common,
                        "--task", "text_to_3d", "--no-clip"], check=True, timeout=None)
        uni = json.loads((metrics / "shape_uni3d.json").read_text())["cos_3d_3d"]
        if uni["n_valid"] != len(meta["tasks"]):
            raise RuntimeError("Incomplete Uni3D matches")
        result["Uni3D_x100"] = 100 * uni["penalized_mean"]
        result["score"] = (100 - result["CD_x100"] + result["Uni3D_x100"]) / 2
    (dest / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)
