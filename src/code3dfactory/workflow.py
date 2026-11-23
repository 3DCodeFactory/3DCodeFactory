import fcntl
import json
from pathlib import Path
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .adapters import external, evidence_files
from .docker_agent import run as docker_run, checked_files
from .provider import Provider
from .storage import Ledger, hash_value, read, save, sha
from .trajectory import export_sft_trajectory
from .validation import package_valid, difficulty_valid, score_attempt, require


class State(TypedDict, total=False):
    tag: dict
    image_spec: dict
    reference: str
    image_attempt: int
    requirements: dict
    rubrics: dict
    audit_attempt: int
    audit: dict
    difficulty: dict
    decontamination: dict
    attempts: list
    current: dict
    views: dict
    visual: dict
    product: dict
    status: str


class Workflow:
    def __init__(self, cfg, seed, root, *, provider=None, runtime=None, synthesis_only=False):
        self.cfg = cfg
        self.seed = dict(seed)
        require(isinstance(seed.get("id"), str) and bool(seed["id"]), "Seed needs id")
        require(seed.get("backend") in {"blender", "threejs"}, "Seed needs explicit backend")
        require(isinstance(seed.get("text"), str) and bool(seed["text"].strip()), "Seed needs text")
        self.root = Path(root).resolve()
        self.ledger = Ledger(self.root / "operations")
        self.assets = Path(cfg.assets)
        self.provider = provider or Provider(cfg, seed["id"])
        self.runtime_override = runtime
        self.synthesis_only = synthesis_only
        self.prompts = {p.stem: p.read_text() for p in (self.assets / "prompts").glob("*.txt")}
        self.cases = [read(p) | {"_root": str(p.parent)} for p in sorted((self.assets / "fewshots").glob("*/case.json"))]
        self.cases = [c for c in self.cases if c["backend"] == seed["backend"]][:cfg.synthesis.fewshot_count]
        self.manifest = {"config": cfg.model_dump(), "seed": self.seed, "synthesis_only": synthesis_only,
                         "assets": {str(p.relative_to(self.assets)): sha(p) for p in sorted(self.assets.rglob("*")) if p.is_file()},
                         "fewshot_ids": [c["id"] for c in self.cases], "schema_version": 1}
        if seed.get("reference"):
            self.manifest["reference_sha256"] = sha(seed["reference"])
        self.fingerprint = hash_value(self.manifest)

    def chat(self, stage, payload, images=(), fewshots=False):
        role = "judge" if stage == "P10" else "synthesis"
        prompt = self.prompts[stage]
        data = {"target": payload}
        images = list(images)
        if fewshots:
            data["fewshots"] = []
            for case in self.cases:
                if stage == "P04":
                    data["fewshots"].append({"id": case["id"], "output": case["requirements"], "image_index": len(images)})
                    images.append(str(Path(case["_root"]) / case["reference"]))
                elif stage == "P05":
                    data["fewshots"].append({"id": case["id"], "input": case["requirements"], "output": case["rubrics"]})
        if images:
            data["image_order"] = [{"index": i, "name": Path(p).name, "role": "target_reference" if i == 0 else "fewshot_or_evidence"} for i, p in enumerate(images)]
        if stage == "P01":
            data["taxonomy"] = read(self.assets / "paper/taxonomy.json")
        prompt += "\n\nOutput strict JSON matching the requested schema."
        payload_hash = {"data": data, "images": [{"path": str(p), "sha256": sha(p)} for p in images],
                        "prompt_sha256": hash_value(prompt), "model": self.cfg.models[role].model_dump()}
        name = stage + "-" + hash_value(payload_hash)[:16]
        return self.ledger.call(name, payload_hash, lambda d: self.provider.chat(role, prompt, data, images, d))

    def runtime(self, stage, payload, name):
        def execute(directory):
            if self.runtime_override:
                return self.runtime_override(stage, payload, directory)
            if stage in {"sample", "collect", "verify"} and self.cfg.runtime.backend == "docker":
                pid = {"sample": "P08-A" if self.seed["backend"] == "blender" else "P08-B", "collect": "P09", "verify": "P11"}[stage]
                prompt = self.prompts[pid]
                if stage == "sample":
                    prompt += "\nWrite your complete submission under /output/artifact/. Return {\"complete\":true}."
                return docker_run(self.cfg, self.provider, stage, payload, directory, prompt)
            return external(self.cfg, stage, payload, directory)
        return self.ledger.call(name, {"payload": payload, "run_fingerprint": self.fingerprint}, execute)

    def package(self, s):
        return {"requirements": s["requirements"], "rubrics": s["rubrics"]}

    def tag(self, s):
        result = self.chat("P01", {"items": [{"id": self.seed["id"], "raw_text": self.seed["text"]}]})
        items = result["items"]
        require(len(items) == 1 and items[0]["id"] == self.seed["id"], "Tagger input ID mismatch")
        tag = items[0]
        require(type(tag["accepted"]) is bool, "accepted must be boolean")
        if tag["accepted"]:
            leaves = {x["id"] for x in read(self.assets / "paper/taxonomy.json")}
            matched = tag["taxonomy_mapping"].get("leaf_ids")
            require(isinstance(matched, list) and bool(matched), "Expected nonempty leaf_ids list")
            require(all(isinstance(leaf, str) and leaf in leaves for leaf in matched), "Unknown taxonomy leaf")
            require(len(matched) == len(set(matched)), "Duplicate taxonomy leaf")
            backend = self.seed["backend"]
            require(tag["downstream_routing"]["backend_suitability"][f"suitable_for_{backend}"] is True, "Seed unsuitable for requested backend")
        return {"tag": tag, "status": "tagged" if tag["accepted"] else "rejected_seed"}

    def image_plan(self, s):
        return {"image_spec": self.chat("P02", {"seed": s["tag"], "target_environment": self.seed["backend"]})}

    def reference(self, s):
        i = s.get("image_attempt", 0) + 1
        if self.seed.get("reference"):
            path = str(Path(self.seed["reference"]).resolve())
        else:
            result = self.ledger.call(f"image-{i:02d}", {"spec": s["image_spec"], "run": self.fingerprint},
                                      lambda d: self.provider.generate_image(s["image_spec"], d))
            path = result["path"]
        decision = self.chat("P03", {"visual_paradigm": s["image_spec"]["form_and_target_analysis"]}, [path])
        require(decision["decision"] in {"pass", "reject", "uncertain"}, "Unknown image decision")
        status = {"pass": "reference_ready", "reject": "retry_image", "uncertain": "needs_image_review"}[decision["decision"]]
        if status == "retry_image" and (self.seed.get("reference") or i >= self.cfg.synthesis.image_candidates):
            status = "rejected_reference"
        return {"reference": path, "image_attempt": i, "status": status}

    def requirements(self, s):
        allow_functions = not (self.seed["backend"] == "blender" and self.cfg.synthesis.blender_static_only)
        value = self.chat("P04", {"seed": s["tag"], "target_environment": self.seed["backend"],
                                 "allow_interactive_functions": allow_functions,
                                 "routing_preferences": self.seed.get("routing_preferences", {})}, [s["reference"]], True)
        require(value["context_C"]["target_environment"] == self.seed["backend"], "Model changed backend")
        return {"requirements": value}

    def rubric(self, s):
        return {"rubrics": self.chat("P05", s["requirements"], [s["reference"]], True)}

    def audit(self, s):
        package = self.package(s)
        static_only = self.cfg.synthesis.blender_static_only
        try:
            package_valid(package, blender_static_only=static_only)
            errors = []
        except (KeyError, TypeError, ValueError) as e:
            errors = [str(e)]
        report = self.chat("P07", {"package": package, "validation_errors": errors,
                                  "blender_static_only": static_only,
                                  "revised_package_schema": {"requirements": "P04 output", "rubrics": "P05 output"}}, [s["reference"]])
        require(type(report["safe_to_export"]) is bool, "safe_to_export must be boolean")
        count = s.get("audit_attempt", 0)
        if report["safe_to_export"] is True and not report.get("revised_package"):
            package_valid(package, blender_static_only=static_only)
            return {"audit": report, "status": "package_ready"}
        revised = report.get("revised_package")
        if revised and count < self.cfg.synthesis.audit_revisions:
            require(revised["requirements"]["context_C"]["target_environment"] == self.seed["backend"], "Audit changed backend")
            return {"requirements": revised["requirements"], "rubrics": revised["rubrics"], "audit": report,
                    "audit_attempt": count + 1, "status": "audit_again"}
        return {"audit": report, "status": "needs_package_review"}

    def difficulty(self, s):
        value = difficulty_valid(self.chat("P06", s["requirements"], [s["reference"]]))
        return {"difficulty": value}

    def guard(self, s):
        
        all_cases = [read(p) | {"root": str(p.parent)} for p in (self.assets / "fewshots").glob("*/case.json")]
        for case in all_cases:
            require(sha(s["reference"]) != sha(Path(case["root"]) / case["reference"]), "Few-shot reference cannot become a training target")
        result = self.runtime("decontaminate", {"seed": self.seed, "package": self.package(s), "reference": s["reference"],
                              "excluded_fewshots": [c["id"] for c in all_cases]}, "decontamination")
        require(result.get("complete") is True and type(result.get("passed")) is bool, "Incomplete decontamination report")
        require(set(result.get("benchmarks", [])) == {"BlenderWorld", "P3D-Bench", "3DCodeBench", "BlenderGym"}, "All four benchmarks must be screened")
        require(result.get("method") and result.get("evidence_files"), "Decontamination needs method and evidence")
        evidence_files(result, self.root / "operations/decontamination")
        export = {"id": self.seed["id"], "reference": s["reference"], **self.package(s), "difficulty": s["difficulty"], "decontamination": result}
        save(self.root / "task-package.json", export)
        return {"decontamination": result, "status": "task_ready" if result["passed"] else "rejected_contamination"}

    def sample(self, s):
        i = len(s.get("attempts", [])) + 1
        
        payload = {"task_prompt": s["requirements"]["task_prompt"], "reference": s["reference"], "backend": self.seed["backend"]}
        receipt = self.runtime("sample", payload, f"attempt-{i:02d}-sample")
        artifact = Path(receipt["artifact"]).resolve()
        op_root = self.root / f"operations/attempt-{i:02d}-sample"
        require(artifact.is_relative_to(op_root), "Artifact must be retained under sampler operation directory")
        require(artifact.is_dir(), "Sampler must return artifact directory")
        files = checked_files(artifact)
        require(bool(files), "Empty artifact")
        trajectory = Path(receipt["trajectory"])
        require(trajectory.resolve().is_relative_to(op_root), "Trajectory must be retained under sampler operation directory")
        require(trajectory.is_file() and trajectory.stat().st_size > 0, "Missing trajectory")
        require(receipt.get("harness") and receipt.get("model"), "Sampler must disclose harness and model")
        return {"current": {"index": i, "sample": receipt, "artifact_files": files, "trajectory_sha256": sha(trajectory)}}

    def collect(self, s):
        a = s["current"]
        report = self.runtime("collect", {"artifact": a["sample"]["artifact"], "reference": s["reference"],
            "backend": self.seed["backend"], "package": self.package(s)}, f"attempt-{a['index']:02d}-collect")
        require(report.get("complete") is True, "Incomplete evidence collection")
        root = self.root / f"operations/attempt-{a['index']:02d}-collect"
        evidence_files(report, root)
        views = report.get("views", [])
        require({v["category"] for v in views} >= {"reference", "overall", "local", "task"}, "Missing complementary view sets")
        for view in views:
            path = (root / view["file"]).resolve()
            require(path.is_relative_to(root) and path.is_file(), "Invalid evidence view path")
        require(checked_files(a["sample"]["artifact"]) == a["artifact_files"], "Collector changed artifact")
        return {"views": report}

    def visual(self, s):
        a = s["current"]
        root = self.root / f"operations/attempt-{a['index']:02d}-collect"
        paths = [s["reference"]] + [str(root / v["file"]) for v in s["views"]["views"]]
        report = self.chat("P10", {"task_prompt": s["requirements"]["task_prompt"],
            "rubrics": s["rubrics"]["visual_rubrics_R_vis"], "view_report": s["views"]}, paths)
        
        evidence_files(report, root)
        return {"visual": report}

    def product(self, s):
        a = s["current"]
        report = self.runtime("verify", {"artifact": a["sample"]["artifact"], "reference": s["reference"],
            "backend": self.seed["backend"], "package": self.package(s)}, f"attempt-{a['index']:02d}-verify")
        evidence_files(report, self.root / f"operations/attempt-{a['index']:02d}-verify")
        require(checked_files(a["sample"]["artifact"]) == a["artifact_files"], "Verifier changed artifact")
        return {"product": report}

    def select(self, s):
        assessment = score_attempt(self.package(s), s["difficulty"], s["views"], s["visual"], s["product"], self.cfg.sampling)
        attempts = s.get("attempts", []) + [{**s["current"], "assessment": assessment}]
        qualifying = [a for a in attempts if a["assessment"]["status"] == "qualified"]
        selected = None
        if assessment["status"] == "needs_evidence":
            status = "needs_evidence"
        elif len(qualifying) >= self.cfg.sampling.qualifying_required:
            selected = max(qualifying, key=lambda a: (a["assessment"]["mean"], -a["index"]))
            status = "admitted"
        elif len(attempts) >= self.cfg.sampling.max_rollouts:
            status = "discarded_unpaired"
        else:
            status = "sample_again"
        save(self.root / "selection.json", {"status": status, "attempts": attempts, "selected": selected,
             "policy": self.cfg.sampling.model_dump(), "run_fingerprint": self.fingerprint})
        if status == "admitted" and selected is not None:
            export_sft_trajectory(
                selected["sample"]["trajectory"],
                output_path=self.root / "sft-export.json",
                compact_window_tokens=self.cfg.runtime.compact_window,
                task_id=self.seed["id"],
                backend=self.seed["backend"],
            )
        return {"attempts": attempts, "status": status}

    def graph(self):
        g = StateGraph(State)
        for name, node in [("P01", self.tag), ("P02", self.image_plan), ("P03", self.reference), ("P04", self.requirements),
                           ("P05", self.rubric), ("P07", self.audit), ("P06", self.difficulty), ("decontaminate", self.guard),
                           ("P08", self.sample), ("P09", self.collect), ("P10", self.visual), ("P11", self.product), ("select", self.select)]:
            g.add_node(name, node)
        g.add_edge(START, "P01")
        g.add_conditional_edges("P01", lambda s: "P02" if s["status"] == "tagged" else END, ["P02", END])
        g.add_edge("P02", "P03")
        g.add_conditional_edges("P03", lambda s: "P04" if s["status"] == "reference_ready" else "P03" if s["status"] == "retry_image" else END, ["P04", "P03", END])
        g.add_edge("P04", "P05")
        g.add_edge("P05", "P07")
        g.add_conditional_edges("P07", lambda s: "P06" if s["status"] == "package_ready" else "P07" if s["status"] == "audit_again" else END, ["P06", "P07", END])
        g.add_edge("P06", "decontaminate")
        g.add_conditional_edges("decontaminate", lambda s: "P08" if s["status"] == "task_ready" and not self.synthesis_only else END, ["P08", END])
        for a, b in [("P08", "P09"), ("P09", "P10"), ("P10", "P11"), ("P11", "select")]:
            g.add_edge(a, b)
        g.add_conditional_edges("select", lambda s: "P08" if s["status"] == "sample_again" else END, ["P08", END])
        return g.compile()

    def run(self):
        with (self.root / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = self.root / "manifest.json"
            if manifest.exists():
                require(read(manifest)["fingerprint"] == self.fingerprint, "Run inputs/config/assets changed; use new output directory")
            else:
                save(manifest, {"fingerprint": self.fingerprint, **self.manifest})
            state = {}
            try:
                for update in self.graph().stream({}, {"recursion_limit": 20 + 10 * self.cfg.sampling.max_rollouts + self.cfg.synthesis.image_candidates + self.cfg.synthesis.audit_revisions}):
                    for node, value in update.items():
                        state.update(value)
                        save(self.root / "state.json", {"last_node": node, **state})
                return state
            except Exception as e:
                save(self.root / "status.json", {"status": "needs_recovery", "error_type": type(e).__name__,
                     "message": "Inspect operation receipts; unknown side effects are never automatically retried."})
                raise
