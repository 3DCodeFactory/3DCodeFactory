"""Frozen text/image embedding index guard. No model-specific similarity guesswork.

--config points to JSON containing index, vectorizer argv and calibrated thresholds.
Vectorizer reads --job and writes text_vector/image_vector + protocol to result_file.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

BENCHMARKS = {"BlenderWorld", "P3D-Bench", "3DCodeBench", "BlenderGym"}


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def cosine(a, b):
    if not a or len(a) != len(b) or any(not math.isfinite(x) for x in [*a, *b]):
        raise ValueError("Invalid embedding dimensions/values")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        raise ValueError("Zero embedding vector")
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def evaluate(index, candidate, text_threshold, image_threshold):
    if not -1 <= text_threshold <= 1 or not -1 <= image_threshold <= 1:
        raise ValueError("Thresholds must be calibrated cosine values in [-1,1]")
    if index["protocol"] != candidate["protocol"]:
        raise ValueError("Embedding protocol/model/revision mismatch")
    if not BENCHMARKS <= index["groups"].keys() or "fewshots" not in index["groups"]:
        raise ValueError("Index must include four frozen benchmarks and own fewshots")
    nearest = {}
    for name, group in index["groups"].items():
        if not group.get("snapshot"):
            raise ValueError("Missing frozen source snapshot identifier")
        nearest[name] = {}
        for mode, threshold in [("text", text_threshold), ("image", image_threshold)]:
            rows = group[mode]
            if not rows:
                raise ValueError("Empty text/image index; screening is incomplete")
            scores = [(cosine(candidate[mode + "_vector"], x["vector"]), x["id"]) for x in rows]
            similarity, ident = max(scores)
            nearest[name][mode] = {"id": ident, "cosine": similarity, "threshold": threshold,
                                    "contaminated": similarity >= threshold}
    passed = not any(x["contaminated"] for group in nearest.values() for x in group.values())
    return {"passed": passed, "nearest": nearest, "protocol": index["protocol"]}


def run(jobpath, configpath):
    job, cfg = read(jobpath), read(configpath)
    if job["stage"] != "decontaminate":
        raise ValueError("Wrong guard stage")
    root = Path(job["output_dir"])
    indexpath = (Path(configpath).resolve().parent / cfg["index"]).resolve()
    vector_job = root / "embedding-job.json"
    vector_result = root / "embedding-result.json"
    payload = job["input"]
    write(vector_job, {"schema_version": 1, "input": {
        "text": payload["seed"]["text"] + "\n\n" + payload["package"]["requirements"]["task_prompt"],
        "image": payload["reference"]}, "result_file": str(vector_result)})
    with (root / "embedding.log").open("wb") as log:
        subprocess.run([*cfg["vectorizer"], "--job", str(vector_job)], stdout=log, stderr=log,
                       timeout=cfg["timeout_seconds"], check=True)
    report = evaluate(read(indexpath), read(vector_result), cfg["text_cosine_threshold"], cfg["image_cosine_threshold"])
    report["index_sha256"] = hashlib.sha256(indexpath.read_bytes()).hexdigest()
    write(root / "similarity-report.json", report)
    write(job["result_file"], {"complete": True, "passed": report["passed"], "benchmarks": sorted(BENCHMARKS),
          "method": "frozen text/image cosine nearest-neighbor guard", "evidence_files": ["similarity-report.json", "embedding-result.json"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True)
    p.add_argument("--config", required=True)
    a = p.parse_args()
    run(a.job, a.config)
