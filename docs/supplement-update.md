# Supplement alignment

The public paper ([`assets/paper/3DCodeFactory.pdf`](../assets/paper/3DCodeFactory.pdf)) includes Appendices A–F: dataset construction, implementation, artifact filtering and human evaluation, additional experiments, examples, and all agent prompts. The [project website](https://3dcodefactory.github.io/) interactively presents the showcase scenes and summarizes Tables S4–S8.

- Platform scope (`synthesis.blender_static_only = true` in `configs/paper.toml`): under the paper profile, the 2,920 Blender tasks target high-fidelity offline static scene construction (`functions_F = []`), whereas the 2,125 Three.js tasks cover real-time browser-based interactive 3D scenes (`0 <= K <= 3` verified via Playwright). Setting `synthesis.blender_static_only = false` enables dynamic Blender function synthesis and verification under the unified `P04`/`P11` protocol.
- Filtering: 13,312 rollouts from 5,283 tasks; 2,389 fail per-metric floors; 833 are below the mean floor or belong to unpaired tasks; 10,090 paired rollouts yield 5,045 winners. The reported overall mean rises from 0.670 to 0.791.
- Calibration uses a disjoint calibration split. Human validation uses 150 tasks and 300 artifacts; GSB agreement is 116/150. The separate 100-task held-out result is automated GSB 87:10:3.
- Single-turn supervision reaches 58.38 on BlenderWorld versus 70.13 for multi-turn supervision on the same 5,045 tasks, with the same optimizer, learning rate, batch size, and one epoch.
- The 765 training steps reported in Appendix B refer specifically to 3DCodeFactory-Data.
- P01 uses a flat `leaf_ids` list. Every matching substantive subject is included without primary/secondary ranking or a fixed count cap. Prompt hashes and runtime validation follow this schema.

These are reported paper results, not metrics recomputed by the public workflow tests. The tests verify orchestration, schema validation, selection, and recovery. Raw experimental trajectories and human annotations are not bundled here.
