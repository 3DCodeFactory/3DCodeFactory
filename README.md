<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.png">
  <img src="assets/wordmark.png" alt="3DCodeFactory" width="52%">
</picture>

<h1 align="center">Scaling Training Data for 3D Code Agents</h1>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/byline-dark.svg">
  <img src="assets/byline-light.svg" width="416" alt="Zhaoyu Wang, Xueru Wen, Xingyu Li, Jie Lou (*, †). Xiaohongshu Inc. · Dots Studio. * Project lead, † Corresponding author.">
</picture>

<p align="center"><a href="https://3dcodefactory.github.io/"><picture><source media="(max-width: 560px)" srcset="assets/badges/project_page-flat.svg 1.7x"><img src="assets/badges/project_page-flat.svg" alt="Project Page"></picture></a>&nbsp;<a href="assets/paper/3DCodeFactory.pdf"><picture><source media="(max-width: 560px)" srcset="assets/badges/paper-flat.svg 1.7x"><img src="assets/badges/paper-flat.svg" alt="Paper PDF"></picture></a>&nbsp;<a href="https://huggingface.co/datasets/wangzhaoyu/3DCodeFactory"><picture><source media="(max-width: 560px)" srcset="assets/badges/dataset-flat.svg 1.7x"><img src="assets/badges/dataset-flat.svg" alt="Hugging Face"></picture></a>&nbsp;<a href="https://opensource.org/licenses/Apache-2.0"><picture><source media="(max-width: 560px)" srcset="assets/badges/license-flat.svg 1.7x"><img src="assets/badges/license-flat.svg" alt="Code License: Apache 2.0"></picture></a></p>

</div>

<p align="center">
  <img src="assets/figures/fig1_teaser_showcase.png" width="100%" alt="3DCodeFactory Showcase">
</p>

## News

- **[2026-11]** Released our [project page](https://3dcodefactory.github.io/), [technical report](assets/paper/3DCodeFactory.pdf), [3DCodeFactory-Data](https://huggingface.co/datasets/wangzhaoyu/3DCodeFactory), and the `code3d` synthesis & verification framework.

## Highlights

### 3DCodeFactory-Data: 10 Domains & 56 Categories

<p align="center">
  <img src="assets/figures/fig2_taxonomy.png" width="98%" alt="Hierarchical 3D Taxonomy across 10 Domains and 56 Categories">
</p>

<p align="center">
  <img src="assets/figures/fig5_dataset_statistics.png" width="98%" alt="3DCodeFactory-Data Statistics">
</p>

[**3DCodeFactory-Data**](https://huggingface.co/datasets/wangzhaoyu/3DCodeFactory) spans **10 primary domains and 56 fine-grained categories** (**87.7%** cross-domain composite scenes), providing **5,045** verified multi-turn trajectories (**2,920 Blender** & **2,125 Three.js**, **5.52B tokens**, median **4,270 LOC** and **413.6 tool calls** per trajectory). Under the default paper profile (`synthesis.blender_static_only = true`), the **Blender** track focuses on high-fidelity offline static modeling and Cycles rendering ($F = \varnothing$), while the **Three.js** track targets browser-native, user-triggered runtime interactivity ($0 \le K \le 3$ verified via Playwright); setting `blender_static_only = false` enables dynamic Blender function synthesis and verification.

### Results

**Fine-tuning on 3DCodeFactory-Data substantially boosts downstream 3D generation and editing.** Across **BlenderWorld**, **P3D-Bench**, **3DCodeBench**, and **BlenderGym**, **Qwen3.5-9B** gains **+27.81** average points (**+50.75** on BlenderWorld), and **Qwen3.8-27B** (**66.78** avg.) surpasses the 2.4T flagship **Qwen3.8-Max** (**62.75** avg.):

| Model | BlenderWorld (Scene ↑) | P3D-Bench (Three.js ↑) | 3DCodeBench (Object ↑) | **Average (↑)** | BlenderGym Editing (PL ↓ / N-CLIP ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GPT-6 Astra | 79.97 | 62.77 | 76.49 | 73.08 | — |
| Claude Opus 5 | 73.04 | 63.31 | 74.12 | 70.16 | — |
| DeepSeek-V4.1-Flash | 76.08 | 60.48 | 73.80 | 70.12 | — |
| Qwen3.8-Max (2.4T) | 60.58 | 55.79 | 71.89 | 62.75 | — |
| Qwen3.5-9B | 7.16 | 31.93 | 46.40 | 28.50 | — |
| &nbsp;&nbsp;+ 3DCodeVerse (2.03M) | 14.34 | 37.04 | 52.07 | 34.48 | — |
| &nbsp;&nbsp;**+ 3DCodeFactory (Ours)** | **57.91** *(+50.75)* | **43.22** *(+11.29)* | **67.80** *(+21.40)* | **56.31** *(+27.81)* | — |
| Qwen3.8-27B | 53.02 | 51.63 | 71.32 | 58.66 | 3.544 / 10.617 |
| &nbsp;&nbsp;+ 3DCodeVerse (2.03M) | 53.58 | 51.00 | 71.76 | 58.78 | — |
| &nbsp;&nbsp;**+ 3DCodeFactory (Ours)** | **70.13** *(+17.11)* | **57.56** *(+5.93)* | **72.65** *(+1.33)* | **66.78** *(+8.12)* | **2.202** *(-37.9%)* / **7.555** *(-28.8%)* |

<p align="center">
  <img src="assets/figures/qualitative_four_benchmarks.png" width="98%" alt="Base and 3DCodeFactory results on BlenderWorld, P3D-Bench, BlenderGym, and 3DCodeBench">
</p>

## Quickstart

[Downstream evaluation scripts and 9B launch example](evaluation/README.md) for BlenderWorld, P3D-Bench, 3DCodeBench and BlenderGym.

```bash
git clone https://github.com/3DCodeFactory/3DCodeFactory.git
cd 3DCodeFactory
uv sync --locked --group dev
uv run pytest -q

cp configs/paper.toml configs/local.toml
# Configure endpoints and runtime adapters in configs/local.toml and export API keys:
# SYNTHESIS_API_KEY, IMAGE_API_KEY, SOLVER_API_KEY, JUDGE_API_KEY
uv run code3d validate --config configs/local.toml --seeds examples/seeds.jsonl
uv run code3d run --config configs/local.toml --seeds examples/seeds.jsonl --output runs/pilot
```

### Reproducing Blender rollouts

The solver uses Claude Code's built-in tools to write and run Blender Python (`bpy`) scripts and inspect renders. Only the judge connects to Blender MCP during evidence collection and verification. This explains why the released SFT trajectories contain no Blender MCP calls.

The [paper profile](configs/paper.toml) sets no overall turn or time limit for the Blender solver. For a bounded pilot, set `max_turns` and `timeout_seconds` under `[runtime.blender_solver]`. See the [adapter guide](docs/adapters.md) for the stage settings and sandbox requirements.

## Repository Structure

| Path | Description | Documentation |
| :--- | :--- | :--- |
| [`src/code3dfactory/`](src/code3dfactory/) | Task synthesis, sandboxed rollout, rubric scoring, SFT trajectory export, and ledger recovery. | [`examples/workflow.mmd`](examples/workflow.mmd) |
| [`assets/prompts/`](assets/prompts/) | Prompt templates for synthesis, rollout, and verification. | [`assets/paper/manifest.json`](assets/paper/manifest.json) |
| [`assets/fewshots/`](assets/fewshots/) | Reference task packages (*Baroque Hall* & *Proof Press*). | [`assets/paper/taxonomy.json`](assets/paper/taxonomy.json) |
| [`configs/`](configs/) | Default paper configuration (`paper.toml`) and JSON Schema. | [`configs/schema.json`](configs/schema.json) |
| [`docs/`](docs/) | Container (`docker`) and external command (`command`) runtime adapter guide. | [`docs/adapters.md`](docs/adapters.md) |
| [`scripts/vector_guard.py`](scripts/vector_guard.py) | Benchmark decontamination guard (`BlenderWorld`, `P3D-Bench`, `3DCodeBench`, `BlenderGym`). | [`docs/supplement-update.md`](docs/supplement-update.md) |

## Citation

If you find **3DCodeFactory** useful, please cite:

```bibtex
@article{wang20263dcodefactory,
  title   = {3DCodeFactory: Scaling Training Data for 3D Code Agents},
  author  = {Wang, Zhaoyu and Wen, Xueru and Li, Xingyu and Lou, Jie},
  year    = {2026},
  url     = {https://3dcodefactory.github.io}
}
```

## License

The code is licensed under [Apache-2.0](https://opensource.org/licenses/Apache-2.0). See the [Hugging Face dataset card](https://huggingface.co/datasets/wangzhaoyu/3DCodeFactory) for dataset terms.
