"""Python 3, standard library only. Check the exported fields and recompute the scores."""
import collections
import csv
import hashlib
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent

def require(test, name):
    if not test:
        raise ValueError(name)

def load_csv(name):
    with (root/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def load_log(name):
    records = [json.loads(line) for line in (root/name).read_text().splitlines()]
    keyed = {row["task_id"]: row for row in records}
    require(len(keyed) == len(records), "duplicate in " + name)
    return keyed

for line in (root/"SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    require(hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name)

rows = load_csv("scores.csv")
run = load_log("run_log.jsonl")
judge = load_log("terra_log.jsonl")
expected = {"bw_%04d" % i for i in range(1, 224)}
require(len(rows) == 223 and {r["task_id"] for r in rows} == set(run) == expected, "task coverage")
require(len(judge) == 210 and set(judge) <= expected, "valid scores")
messages = collections.defaultdict(set)
calls = collections.Counter()
for row in load_csv("actions.csv"):
    t = row["task_id"]
    require(row["source"] == run[t]["event_source"], t)
    messages[t].add(row["message_index"])
    calls[t] += int(bool(row["tool_name"]))

for row in rows:
    t = row["task_id"]
    r = run[t]
    require(r["model"] == "Qwen3.8-27B" and r["subtype"] == "success" and r["stop_reason"] == "end_turn", t)
    require(r["submission_sha256"] == row["submission_sha256"] and r["num_turns"] == int(row["num_turns"]), t)
    require(0 < len(messages[t]) == r["observed_messages"] and calls[t] == r["observed_tool_calls"], t)
    score = 0
    if t in judge:
        j = judge[t]
        require(j["submission_sha256"] == r["submission_sha256"] and row["status"] == "valid", t)
        score = (j["rubric_score"] + j["dimension_score"]) / 2
        for x in (j["score"], j["reward"] * 100, float(row["valid_score"])):
            require(abs(score - x) < 1e-6, t)
    else:
        require(not row["valid_score"] and row["status"] != "valid", t)
    require(abs(score - float(row["score_for_223"])) < 1e-6, t)

for label, group in [("Overall", rows), ("Text", [r for r in rows if r["modality"]=="text"]),
                     ("Multimodal", [r for r in rows if r["modality"]!="text"]),
                     ("Valid only", [r for r in rows if r["status"]=="valid"])]:
    print(label, len(group), "%.2f" % statistics.mean(float(r["score_for_223"]) for r in group))
print("Verified 223 unique final runs and 210 valid judge records.")
