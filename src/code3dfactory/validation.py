import math


GROUPS = ("visual_rubrics_R_vis", "specification_rubrics_R_spec", "functional_rubrics_R_func")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def package_valid(package, *, blender_static_only=True):
    req, rub = package["requirements"], package["rubrics"]
    require(bool(req["task_prompt"].strip()), "Empty solver prompt")
    context = req["context_C"]
    require(context["target_environment"] in {"blender", "threejs"}, "Unsupported backend")
    require(context["requirement_style"] in {"professional", "ordinary"}, "Invalid persona")
    require(bool(context["deliverables"]), "Missing deliverables")
    require(context["reference_mode"] in {"faithful_reconstruction", "local_modification", "grounded_extension"}, "Invalid reference mode")
    spec = req["specification_S"]
    for key in ("core_subjects_and_parts", "spatial_and_dimensional_params", "geometry_instantiation_constraint"):
        require(bool(spec[key]), f"Missing specification {key}")
    funcs = req["functions_F"]
    require(len(funcs) <= 3, "At most three functions")
    if blender_static_only and context["target_environment"] == "blender":
        require(not funcs, "Paper profile: Blender tasks are static (set synthesis.blender_static_only = false to enable Blender functions)")
    for f in funcs:
        for k in ("id", "trigger_control", "target_component", "expected_transition"):
            require(bool(f[k]), f"Function missing {k}")
    require(len({f["id"] for f in funcs}) == len(funcs), "Duplicate functions")
    counts = [(3, 6), (2, 5), (0, 3)]
    for group, prefix, (minimum, maximum) in zip(GROUPS, "VSF", counts):
        items = rub[group]
        require(minimum <= len(items) <= maximum, f"Invalid quota for {group}")
        require(len({x["id"] for x in items}) == len(items), "Duplicate rubric IDs")
        for i, item in enumerate(items, 1):
            require(item["id"] == f"{prefix}{i:02d}", "Rubric IDs must be sequential")
            require(bool(item["criterion"]), "Empty rubric")
            mode = item["score_mode"]
            require(mode in {"binary", "tiered_0_05_1"}, "Invalid rubric score mode")
            keys = {"0", "1"} if mode == "binary" else {"0", "0.5", "1"}
            require(keys <= item["scoring_anchors"].keys(), "Missing grading anchors")
            require(all(isinstance(item["scoring_anchors"][k], str) and item["scoring_anchors"][k].strip() for k in keys), "Empty grading anchors")
            if prefix == "F":
                require(bool(item["trigger_action"]) and bool(item["expected_response"]), "Missing function test")
    require({x["id"] for x in rub[GROUPS[2]]} == {f["id"] for f in funcs}, "Function/rubric mismatch")
    return package


def difficulty_valid(value):
    for key in ("content_complexity", "geometry_complexity"):
        v = value[key]
        require(type(v["score"]) is int and 1 <= v["score"] <= 5, "Difficulty must be integer 1..5")
        require(bool(v["reason"]), "Difficulty needs evidence")
    return value


def score_attempt(package, difficulty, views, visual, product, policy):
    """Recompute all scores from rubric items. Missing evidence holds the attempt."""
    require(product.get("original_files_modified") is False, "Verifier must confirm immutable artifact")
    if visual.get("recapture_requests"):
        return {"status": "needs_evidence"}
    raw = {}
    for group, output, name in zip(GROUPS, [visual.get("visual_rubric_results", []), product.get("specification_results", []), product.get("functional_results", [])], ["vis", "spec", "func"]):
        expected = package["rubrics"][group]
        if not expected:
            require(not output, "Unexpected results for N/A dimension")
            continue
        require(len(output) == len(expected) and {x["id"] for x in output} == {x["id"] for x in expected}, "Judge result IDs differ from rubrics")
        if any(x.get("status") != "scored" or not x.get("evidence_files") for x in output):
            return {"status": "needs_evidence"}
        scores = []
        for item in expected:
            result = next(x for x in output if x["id"] == item["id"])
            value = result.get("score")
            allowed = {0, 1} if item["score_mode"] == "binary" else {0, 0.5, 1}
            require(type(value) in (int, float) and math.isfinite(value) and value in allowed, "Invalid rubric score")
            scores.append(value)
        raw[name] = sum(scores) / len(scores)
    for name, result in [("stab", views.get("display_stability", {})), ("aes", visual.get("aesthetics_evaluation", {}))]:
        tier = result.get("tier")
        if type(tier) is not int or not 1 <= tier <= 5 or not result.get("evidence_files"):
            return {"status": "needs_evidence"}
        raw[name] = tier / 5
    adjusted = dict(raw)
    offset = policy.geometry_offsets[difficulty["geometry_complexity"]["score"] - 1]
    adjusted["vis"] += offset
    if policy.clip_visual:
        adjusted["vis"] = min(1, adjusted["vis"])
    mean = sum(adjusted.values()) / len(adjusted)
    passed = all(x + 1e-12 >= policy.dimension_floor for x in adjusted.values()) and mean + 1e-12 >= policy.mean_floor
    return {"status": "qualified" if passed else "rejected", "raw_scores": raw, "scores": adjusted,
            "geometry_offset": offset, "mean": mean, "applicable_dimensions": list(adjusted)}
