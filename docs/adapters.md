# Adapter Protocol v1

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
