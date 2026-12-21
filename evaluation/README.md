# Downstream evaluation

Use the same runner for Qwen3.5-9B and Qwen3.8-27B, before and after fine-tuning. Start with one task. Each run records its task IDs, model, prompt, Claude Code trace and request budgets.

For Base and SFT comparisons, use the same task IDs, Claude Code version and judge.

| Benchmark | Agent workspace | Scoring |
|---|---|---|
| [BlenderWorld](https://github.com/QwenLM/BlenderWorld/blob/dd4f3571faed4ed45cc720ac94835534b9f67836/docs/harbor.md) | Harbor task instructions and inputs, Blender 4.2.10 CLI and MCP. Save `exports/final.blend` and requested exports. | Package each submission and run the separate BlenderWorld evaluator. |
| [P3D-Bench](https://github.com/SpatiaOS/P3D-Bench/tree/983866fcbba8a275c0b8731418ef4579e6858aff) | Image-to-3D, Three.js. Inspect the reference and contract, compile and preview `scene.js`. | Compile predictions, score geometry and visual similarity, then summarize. |
| [3DCodeBench](https://github.com/gaoypeng/3dcodebench/blob/42c7780ed3fcbd466f17f058f62e7996233777f7/tasks/coding_agent/run_claude_agent.sh) | Text-to-3D prompt, Blender 5.0.0, one Python script and `.agent_done`. | Export GLBs, measure yaw-aligned Chamfer distance and Uni3D similarity. |
| [BlenderGym](https://github.com/richard-guyunqi/BlenderGym-Open/tree/7ea1c97f9bbadc5429125e858916c5f89ac8e725) | Blender 3.6 with Infinigen, a starting scene, script and target views. Edit `solution.py`. | Compute PL and N-CLIP for the submitted edit and average across tasks. |

## Run a 9B example

Use Linux x86-64 with Python 3.12, Docker and Git. Run commands from the 3DCodeFactory checkout. Each task gets a fresh non-root container with the built-in coding tools. Only BlenderWorld loads an MCP server.

On the inference machine, use a vLLM environment with vision, tool calling and the Anthropic Messages API. This [9B launcher](serve_9b.sh) targets vLLM 0.32.0 with BF16 on port 8000. Set `TP` to the number of GPUs used for tensor parallelism (4 in the example). Supply your own fine-tuned checkpoint for SFT.

```bash
export MODEL=Qwen/Qwen3.5-9B EVAL_MODEL=qwen9b TP=4
bash evaluation/serve_9b.sh
```

For SFT, restart the server with `MODEL` pointing to your exported checkpoint. vLLM reads the context window from the checkpoint. Our 9B Base configuration supported 262,144 tokens. Our SFT checkpoint supported 393,216 with YaRN factor 1.5. Use the limits supported by your weights.

All four benchmarks support Claude Code 2.1.251 (default) and 2.1.220. To use 2.1.220, run this on the controller before building the image and running the benchmark. Keep the variable set for both steps.

```bash
export EVAL_CC_VERSION=2.1.220
```

Each version has its own image tag. Run `unset EVAL_CC_VERSION` to return to 2.1.251.

On the controller, set the API root reachable from Docker. The runner maps `host.docker.internal` to the Docker host. For a remote server, replace the host and port. Set `EVAL_API_KEY` privately if your endpoint requires it. Use a dedicated inference endpoint. Keep grader credentials out of the generation container.

```bash
export EVAL_BASE_URL=http://host.docker.internal:8000 EVAL_MODEL=qwen9b
export P3D="$PWD/runs/upstream/P3D-Bench"
git clone https://github.com/SpatiaOS/P3D-Bench.git "$P3D"
git -C "$P3D" checkout 983866fcbba8a275c0b8731418ef4579e6858aff
python3 -m pip install -e "$P3D"
python3 evaluation/build.py p3d --repo "$P3D"
python3 evaluation/run.py p3d run --repo "$P3D" --split demo --limit 1 --out runs/9b-demo
```

Grade in a separate disposable environment with only the necessary files and credentials. Generated scripts and Blender projects can execute code. On the grading worker, install Node.js 22 and the geometry dependencies. Use the same checkout and run directory. This first check measures geometry only.

```bash
export P3D="$PWD/runs/upstream/P3D-Bench"
python3 -m pip install -e "$P3D[geometry]"
python3 evaluation/run.py p3d score --repo "$P3D" --out runs/9b-demo --geometry-only
```

For full P3D scoring, install `$P3D[all]`, configure the judge in `configs/judge.yaml` and `configs/models.yaml` in the P3D checkout, and omit `--geometry-only`. Prepare the [full image split](https://github.com/SpatiaOS/P3D-Bench/blob/983866fcbba8a275c0b8731418ef4579e6858aff/docs/DATA.md) before running without `--split demo`.

## Other benchmarks

Clone the pinned upstream releases once. Use separate Python environments for the graders if their dependencies conflict.

```bash
export BW="$PWD/runs/upstream/BlenderWorld"
export CB="$PWD/runs/upstream/3dcodebench"
export BG="$PWD/runs/upstream/BlenderGym"
git clone https://github.com/QwenLM/BlenderWorld.git "$BW"
git -C "$BW" checkout dd4f3571faed4ed45cc720ac94835534b9f67836
git clone https://github.com/gaoypeng/3dcodebench.git "$CB"
git -C "$CB" checkout 42c7780ed3fcbd466f17f058f62e7996233777f7
git clone https://github.com/richard-guyunqi/BlenderGym-Open.git "$BG"
git -C "$BG" checkout 7ea1c97f9bbadc5429125e858916c5f89ac8e725
```

### BlenderWorld

```bash
python3 -m pip install -e "$BW"
bw download --output "$BW/data/BlenderWorld"
python3 evaluation/build.py blenderworld --repo "$BW"
python3 evaluation/run.py blenderworld run --repo "$BW" --data "$BW/data/BlenderWorld" --task bw_0001 --out runs/9b-bw
python3 evaluation/run.py blenderworld score --repo "$BW" --data "$BW/data/BlenderWorld" --out runs/9b-bw --grader-dry-run
```

For full scoring, configure [the three evaluator roles](https://github.com/QwenLM/BlenderWorld/blob/dd4f3571faed4ed45cc720ac94835534b9f67836/docs/evaluation.md), install Node.js 22.17.0, Blender 4.2.10, ffmpeg and the same Claude Code version you used for generation, then omit `--grader-dry-run`. The grader checks the installed version against the `claude_code` field in `manifest.json`. You can inspect the local copy of the grader under `scores-*/runtime/`. Set `EVAL_JUDGE_EFFORT=xhigh` if the separate Claude Code judge endpoint lacks `max`.

### 3DCodeBench

Download the [seed-0 categories](https://huggingface.co/datasets/YipengGao/3DCode) into `$CB/benchmark/categories`. Each category needs its prompt and reference GLB or reference Python script. Use the upstream metric dependencies, Blender 5.0.0 and `UNI3D_REPO` pointing to [Uni3D](https://github.com/baaivision/Uni3D) for grading. Pass `--chamfer-only` for a diagnostic without Uni3D.

```bash
python3 evaluation/build.py 3dcodebench --repo "$CB"
python3 evaluation/run.py 3dcodebench run --repo "$CB" --data "$CB/benchmark/categories" --task ArmChair_seed0 --out runs/9b-code
python3 evaluation/run.py 3dcodebench score --repo "$CB" --data "$CB/benchmark/categories" --out runs/9b-code --blender /opt/blender-5.0.0/blender
```

### BlenderGym

Follow [upstream setup](https://github.com/richard-guyunqi/BlenderGym-Open/tree/7ea1c97f9bbadc5429125e858916c5f89ac8e725) to prepare `bench_data`, the goal renders, the scoring environment and a portable Linux Blender 3.6 installation with Infinigen. The runtime directory must contain the executable and its Python dependencies. The build verifies that Blender can import Infinigen.

```bash
export BG_RUNTIME="$BG/infinigen/blender"
python3 evaluation/build.py blendergym --repo "$BG" --blender-runtime "$BG_RUNTIME"
python3 evaluation/run.py blendergym run --repo "$BG" --data "$BG/bench_data" --task geometry1 --out runs/9b-gym
python3 evaluation/run.py blendergym score --repo "$BG" --data "$BG/bench_data" --blender "$BG_RUNTIME/blender" --out runs/9b-gym
```

## Run controls

- Replace `run` with `list` to inspect IDs or `prepare` to inspect the inputs and prompt without Docker or inference. Choose a new `--out` directory per run. Repeat `--task` for a subset or omit both `--limit` and `--task` for the split. Scoring reads the recorded list and stops on incomplete tasks.
- Both Claude Code versions request `max` effort. The runner retries with `xhigh` only after an explicit effort validation error. Set `EVAL_EFFORT=xhigh` for a known incompatible endpoint. Sampling uses temperature 1, top-p 0.95 and top-k 20.
- Provide `/v1/messages` and `/v1/messages/count_tokens`. If `/v1/models` omits limits, set `EVAL_CONTEXT` and `EVAL_MAX_OUTPUT`. Compaction uses the full context window. Output is limited by the model ceiling and the remaining context.
- There is no overall generation or grading deadline. The runner sets no HTTP timeout on requests to the inference server. Independent provider, tool and infrastructure limits can still apply. Monitor long runs and stop them manually if needed.
- `manifest.json` records the selection. Each task has `instruction.md`, `workspace/`, `agent.jsonl` and `runtime.log`. Each grading invocation writes a new `scores-*` directory.
