# Runtime adapters

## Blender settings

The [paper profile](../configs/paper.toml) uses Claude Code 2.1.251 and Blender 4.2.10 LTS. The stages have different tools.

| Stage | Role | Tool access |
| --- | --- | --- |
| `sample` | Solver | Claude Code built-ins. Write and edit Python scripts, run Blender through Bash, and inspect renders with Read. No MCP servers are registered. |
| `collect`, `verify` | Judge | Blender MCP for scene inspection and multi-view rendering. The submitted artifact is mounted read-only. |

The solver uses maximum reasoning effort, a 1,000,000-token context setting, a 393,216-token compaction window, and a 128,000-token output budget per request. The original runs used adaptive thinking. Check that your model endpoint supports these settings. The number of independent attempts (`sampling.max_rollouts`) is separate from the number of turns in one attempt.

The paper profile sets `bypassPermissions` for the Blender solver. Use it only in a disposable, isolated environment. To bound a pilot, uncomment `max_turns` and `timeout_seconds` in `[runtime.blender_solver]`. Omitted limits in this table leave the corresponding solver budget uncapped. Configurations that omit the entire table retain the general runtime limits.

### Docker

Set `runtime.backend = "docker"` and `runtime.scaffold = "claude-code"`. Supply a pinned image ID or digest in `runtime.docker_images.blender`. The image needs Claude Code and Blender for sampling, plus the configured `blender_mcp_command` for the judge. Set the solver and judge base URLs to Anthropic-compatible endpoints for Claude Code. The workflow also uses an OpenAI-compatible endpoint for visual scoring. The portable `openai-tools` scaffold only supports `exec` and `view_image`.

### External commands (Adapter Protocol v1)

The default `command` backend passes the configuration to your adapter in `settings.runtime`. For Blender sampling with Claude Code, read `settings.runtime.blender_solver` and leave MCP disabled. The wrapper enforces the process timeout. The external adapter controls CLI flags, tool registration, and turn limits.

Adapter commands are configured as fixed `argv` arrays in `runtime.commands`. For each stage invocation, the workflow appends `--job ABSOLUTE_JSON_PATH`:

```json
{
  "schema_version": 1,
  "stage": "sample",
  "input": {},
  "settings": {"models": {}, "runtime": {}},
  "output_dir": "/run/operations/attempt-01-sample",
  "result_file": "/run/operations/attempt-01-sample/adapter-result.json"
}
```

Write `result_file` only after the stage finishes and all referenced output files are flushed inside `output_dir`.

## Sampling (`sample`)

`input` contains `task_prompt`, `reference` (image path), and `backend` (`blender` or `threejs`). Expected `result_file`:

```json
{
  "artifact": "/run/operations/attempt-01-sample/artifact",
  "trajectory": "/run/operations/attempt-01-sample/trajectory.json",
  "model": "model-name",
  "harness": "harness-name"
}
```

## Evidence Collection (`collect`) and Verification (`verify`)

`collect` and `verify` receive `artifact`, `reference`, `backend`, and `package` (`requirements` and `rubrics`).
- `collect` executes `P09`, rendering `reference`, `overall`, `local`, and `task` view sets and recording `display_stability` (`tier` 1..5 and `evidence_files`).
- `verify` executes `P11`, returning `specification_results`, `functional_results`, and `original_files_modified: false` without mutating the submitted artifact.

## Decontamination (`decontaminate`)

`decontaminate` compares candidate text and reference images against `BlenderWorld`, `P3D-Bench`, `3DCodeBench`, and `BlenderGym`:

```json
{
  "complete": true,
  "passed": true,
  "benchmarks": ["BlenderWorld", "P3D-Bench", "3DCodeBench", "BlenderGym"],
  "method": "cosine-similarity-guard",
  "evidence_files": ["similarity-report.json"]
}
```

`scripts/vector_guard.py` implements cosine nearest-neighbor screening given an embedding index and vectorizer command:

```toml
decontaminate = ["python3", "scripts/vector_guard.py", "--config", "guard.json"]
```
