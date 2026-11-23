"""Workflow orchestration tests."""
from copy import deepcopy
from pathlib import Path
import json
from PIL import Image
import pytest
from code3dfactory.config import load
from code3dfactory.storage import Ledger, Pending, read, save, sha
from code3dfactory.workflow import Workflow
from code3dfactory.validation import package_valid, score_attempt


ROOT = Path(__file__).resolve().parents[1]


class FixtureProvider:
    def __init__(self, backend, scores=None):
        name = "press" if backend == "blender" else "hall"
        self.case = read(ROOT / f"assets/fewshots/{name}/case.json")
        self.calls = []
        self.scores = scores or [1, 1]

    def chat(self, role, prompt, payload, images, directory):
        stage = directory.name.split("-")[0]
        self.calls.append(stage)
        target = payload["target"]
        if stage == "P01":
            return {"items": [{"id": target["items"][0]["id"], "accepted": True,
                    "taxonomy_mapping": {"leaf_ids": ["D04L04"]},
                    "downstream_routing": {"backend_suitability": {"suitable_for_blender": True, "suitable_for_threejs": True}}}]}
        if stage == "P02":
            return {"form_and_target_analysis": {"visual_paradigm": "model_replication_style"},
                    "image_generation_call": {"image_prompt": "test fixture"}}
        if stage == "P03":
            return {"decision": "pass"}
        if stage == "P04":
            return deepcopy(self.case["requirements"])
        if stage == "P05":
            return deepcopy(self.case["rubrics"])
        if stage == "P06":
            return {key: {"score": 4, "reason": "offline fixture"} for key in ["geometry_complexity", "content_complexity"]}
        if stage == "P07":
            return {"safe_to_export": True, "revised_package": None}
        if stage == "P10":
            score = self.scores[min(self.calls.count("P10") - 1, len(self.scores) - 1)]
            return {"visual_rubric_results": [{"id": r["id"], "status": "scored", "score": score,
                        "evidence_files": ["frame.png"]} for r in self.case["rubrics"]["visual_rubrics_R_vis"]],
                    "aesthetics_evaluation": {"tier": 4, "evidence_files": ["frame.png"]}, "recapture_requests": []}
        raise AssertionError(stage)

    def generate_image(self, spec, directory):
        p = directory / "reference.png"
        Image.new("RGB", (20, 20), (110, 90, 70)).save(p)
        return {"path": str(p), "sha256": sha(p)}


class FixtureRuntime:
    def __init__(self, case, scores=None):
        self.calls = []
        self.case = case

    def __call__(self, stage, payload, directory):
        self.calls.append((stage, deepcopy(payload)))
        if stage == "decontaminate":
            save(directory / "guard.json", {"fixture_only": True})
            return {"complete": True, "passed": True, "method": "cosine-similarity-guard",
                    "benchmarks": ["BlenderWorld", "P3D-Bench", "3DCodeBench", "BlenderGym"], "evidence_files": ["guard.json"]}
        if stage == "sample":
            require_keys = {"task_prompt", "reference", "backend"}
            assert set(payload) == require_keys
            art = directory / "artifact"
            art.mkdir()
            (art / ("scene.blend" if payload["backend"] == "blender" else "index.html")).write_text("fixture")
            save(directory / "trajectory.json", [{"fixture_only": True}])
            return {"artifact": str(art), "trajectory": str(directory / "trajectory.json"), "harness": "test-fixture", "model": "test-fixture"}
        if stage == "collect":
            Image.new("RGB", (20, 20), (100, 100, 100)).save(directory / "frame.png")
            return {"complete": True, "views": [{"file": "frame.png", "category": cat} for cat in ["reference", "overall", "local", "task"]],
                    "display_stability": {"tier": 4, "evidence_files": ["frame.png"]}}
        if stage == "verify":
            save(directory / "inspection.json", {"fixture_only": True})
            def results(group):
                return [{"id": r["id"], "status": "scored", "score": 1, "evidence_files": ["inspection.json"]} for r in self.case["rubrics"][group]]
            return {"original_files_modified": False, "specification_results": results("specification_rubrics_R_spec"),
                    "functional_results": results("functional_rubrics_R_func")}
        raise AssertionError(stage)


def create(tmp_path, backend="blender", scores=None):
    cfg = load(ROOT / "configs/paper.toml")
    provider = FixtureProvider(backend, scores)
    runtime = FixtureRuntime(provider.case)
    workflow = Workflow(cfg, {"id": "fixture-target", "text": "test target", "backend": backend}, tmp_path / "run", provider=provider, runtime=runtime)
    return workflow, provider, runtime


@pytest.mark.parametrize("backend", ["blender", "threejs"])
def test_best_of_two_and_resume(tmp_path, backend):
    w, provider, runtime = create(tmp_path, backend, [0, 0.5, 1])
    state = w.run()
    assert state["status"] == "admitted"
    assert len(state["attempts"]) == 3
    selection = read(w.root / "selection.json")
    assert selection["selected"]["index"] == 3
    if backend == "blender":
        assert "func" not in selection["selected"]["assessment"]["scores"]
    assert len([x for x in runtime.calls if x[0] == "sample"]) == 3
    count = (len(provider.calls), len(runtime.calls))
    assert w.run()["status"] == "admitted"
    assert (len(provider.calls), len(runtime.calls)) == count


def test_six_rollouts_one_qualifying_is_discarded(tmp_path):
    w, _, _ = create(tmp_path, scores=[1, 0, 0, 0, 0, 0])
    assert w.run()["status"] == "discarded_unpaired"
    selection = read(w.root / "selection.json")
    assert selection["selected"] is None
    assert len(selection["attempts"]) == 6


def test_unknown_side_effect_is_held(tmp_path):
    ledger = Ledger(tmp_path)
    calls = []
    def fail(directory):
        calls.append(1)
        raise ConnectionError("request may have executed")
    with pytest.raises(ConnectionError):
        ledger.call("op", {"x": 1}, fail)
    with pytest.raises(Pending):
        ledger.call("op", {"x": 1}, fail)
    assert calls == [1]


def test_config_drift_prevents_replay(tmp_path):
    w, _, _ = create(tmp_path)
    w.run()
    changed = w.cfg.model_copy(deep=True)
    changed.sampling.mean_floor = 0.7
    other = Workflow(changed, w.seed, w.root)
    with pytest.raises(ValueError, match="changed"):
        other.run()


def test_cached_artifact_tampering_is_rejected(tmp_path):
    w, _, _ = create(tmp_path)
    w.run()
    art = Path(read(w.root / "selection.json")["selected"]["sample"]["artifact"])
    (art / "scene.blend").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        w.run()


def test_missing_evidence_holds_without_resampling(tmp_path):
    w, _, runtime = create(tmp_path)
    orig = runtime.__call__
    def bad(stage, payload, directory):
        value = orig(stage, payload, directory)
        if stage == "verify":
            value["specification_results"][0]["status"] = "blocked"
        return value
    w.runtime_override = bad
    assert w.run()["status"] == "needs_evidence"
    assert len([x for x in runtime.calls if x[0] == "sample"]) == 1


def test_paper_assets_and_static_function_contract():
    assert len(read(ROOT / "assets/paper/taxonomy.json")) == 56
    manifest = read(ROOT / "assets/paper/manifest.json")
    for pid, record in manifest["prompts"].items():
        assert sha(ROOT / f"assets/prompts/{pid}.txt") == record["sha256"]
    for p in (ROOT / "assets/fewshots").glob("*/case.json"):
        case = read(p)
        package_valid(case)
    press = read(ROOT / "assets/fewshots/press/case.json")
    press["requirements"]["functions_F"] = [{"id": "F01", "trigger_control": "driver", "target_component": "Roller", "expected_transition": "rotates"}]
    press["rubrics"]["functional_rubrics_R_func"] = [{
        "id": "F01", "criterion": "Roller driver rotation", "trigger_action": "set roller_drive=1",
        "expected_response": "roller rotates", "score_mode": "tiered_0_05_1",
        "scoring_anchors": {"0": "no motion", "0.5": "partial", "1": "full rotation"},
    }]
    with pytest.raises(ValueError, match="static"):
        package_valid(press)
    assert package_valid(press, blender_static_only=False) is press


def test_blender_static_flag_propagates_to_p04(tmp_path):
    w_static, prov_static, _ = create(tmp_path / "static", backend="blender")
    captured = []
    orig = prov_static.chat
    def spy(role, prompt, payload, images, directory):
        if directory.name.startswith("P04-"):
            captured.append(payload["target"]["allow_interactive_functions"])
        return orig(role, prompt, payload, images, directory)
    prov_static.chat = spy
    w_static.run()
    assert captured == [False]

    cfg_dyn = load(ROOT / "configs/paper.toml")
    cfg_dyn.synthesis.blender_static_only = False
    prov_dyn = FixtureProvider("blender")
    captured_dyn = []
    orig_dyn = prov_dyn.chat
    def spy_dyn(role, prompt, payload, images, directory):
        if directory.name.startswith("P04-"):
            captured_dyn.append(payload["target"]["allow_interactive_functions"])
        return orig_dyn(role, prompt, payload, images, directory)
    prov_dyn.chat = spy_dyn
    w_dyn = Workflow(cfg_dyn, {"id": "dyn-blender", "text": "test target", "backend": "blender"},
                     tmp_path / "dyn", provider=prov_dyn, runtime=FixtureRuntime(prov_dyn.case), synthesis_only=True)
    assert w_dyn.run()["status"] == "task_ready"
    assert captured_dyn == [True]


def test_threshold_boundaries_and_raw_scores(tmp_path):
    w, provider, runtime = create(tmp_path, scores=[1.0, 1.0])
    state = w.run()
    result = state["attempts"][0]["assessment"]
    assert result["raw_scores"]["vis"] == 1.0
    assert result["scores"]["vis"] == 1.0
    assert result["status"] == "qualified"


@pytest.mark.parametrize("leaf_ids", [["D04L04"], ["D01L01", "D02L01", "D03L01", "D04L04"]])
def test_taxonomy_all_matching_leaves(tmp_path, leaf_ids):
    w, provider, _ = create(tmp_path)
    original = provider.chat
    def tagged(*args, **kwargs):
        result = original(*args, **kwargs)
        result["items"][0]["taxonomy_mapping"] = {"leaf_ids": leaf_ids}
        return result
    provider.chat = tagged
    assert w.tag({})["tag"]["taxonomy_mapping"]["leaf_ids"] == leaf_ids


@pytest.mark.parametrize("leaf_ids", [[], None, "D01L01", ["D99L99"], ["D01L01", "D01L01"], [123], [{}]])
def test_taxonomy_invalid_leaves(tmp_path, leaf_ids):
    w, provider, _ = create(tmp_path)
    original = provider.chat
    def tagged(*args, **kwargs):
        result = original(*args, **kwargs)
        result["items"][0]["taxonomy_mapping"] = {"leaf_ids": leaf_ids}
        return result
    provider.chat = tagged
    with pytest.raises(ValueError):
        w.tag({})
