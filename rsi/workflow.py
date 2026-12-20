"""LangGraph stages for one evaluation specification. Model calls use narrow role payloads."""
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from .axes import axis_regressions, axis_scores, fails_axis, frozen_criteria, pick_focus, review_axes
from .case_graph import build_case_graph
from .cases import (diagnose_frozen_hold, evaluator_audit, extract_case_facts, extract_required_facts, new_case_result,
                    review_repair, upstream_rows)
from .composition import carry_repairs, compose_candidate
from .contrast import candidates, check_rejected, check_validation, confirm, induce
from .fewshot import check_held_out_examples, few_shot_candidate, few_shot_config, target_steps
from .history import iter_rounds, round_offset
from .memory import memory_config, recall_checked, remember, select_lessons
from .model import BudgetExceeded, PIPELINE_FORMS, PROMPT_FORMS, request_reserve
from .diagnostics import diagnostic_min_calls, validate_diagnostic
from .frozen_pool import (audit_frozen_pool, freeze_development_pool, generate_control_pairs,
                          select_frozen_pool, validate_frozen_pool)
from .joint_search import (apply_cost_objective, effective_id, hierarchical_variants, joint_rank, llm_steps, profile_variants,
                           validate_joint_search)
from .optimization_layers import check_validation_project, layer_enabled, resolve_layers, role_validation
from .profile_guard import guard_task_profiles
from .regression_checks import learn_regression_checks, regression_failures
from .role_search import check_held_out_role_cases, validate_role_search
from .pipeline import (PipelineExecutionError, execute, pipeline_structure, seen_fanout, structure_locked, trace_task_calls,
                       validate_pipeline)
from .redesign import redesign_candidate, redesign_config, update_frontier
from .sandbox import CodeStepError, run_policy, verify_new_code
from .step_reward import learn_step_rewards, score_traces, step_reward_config
from .reliability import (async_verify_checks, build_scoring_sheet, grade_error, grade_output, grading_evidence,
                          falls_short, is_ready, item_weights, readiness, run_score, same_output, score_delta,
                          validate_full_score_exception, verify_pair)
from .rubric import audit
from .scope import independent_frozen_diagnostic, scoped_hold
from .trial import (ReservedCalls, case_cost, case_requests, final_evaluation_cost, fanout_shortfalls, left, locked,
                    traced_runs)


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


RESEARCH_FEATURES = ("finesure", "blind_verifier", "refchecker", "toolbh", "textgrad",
                     "evalgen", "cove", "synthetic_controls")
# These run only when named explicitly. Synthetic pairs are generated after selection is locked and never
# reach selection or release. FineSurE spends one diagnosis call per run extracting required facts, which
# only a guide that lists facts to carry can use; on the 31-scenario benchmark it found facts in 2 runs and
# raised no finding.
OPT_IN_FEATURES = ("synthetic_controls", "finesure")


def research_features(manifest):
    settings = manifest.get("research_features", {})
    if settings == "baseline":
        return dict.fromkeys(RESEARCH_FEATURES, False)
    if not isinstance(settings, dict) or set(settings) - {"default", *RESEARCH_FEATURES}:
        raise ValueError("research_features must be baseline or a mapping of known feature names")
    if any(type(value) is not bool for value in settings.values()):
        raise ValueError("research_features overrides must be boolean")
    return {name: settings.get(name, False if name in OPT_IN_FEATURES else settings.get("default", True))
            for name in RESEARCH_FEATURES}


def baseline_pipeline(manifest, approved):
    pipeline = approved or manifest.get("pipeline")
    # An approved pipeline may carry examples from an earlier run whose design cases are held out in this one.
    check_held_out_examples(pipeline, manifest, *role_validation(manifest))
    route = manifest.get("revise_on_rejection")
    if "revise_on_rejection" not in manifest:
        return pipeline
    if (not isinstance(route, list) or len(route) < 2
            or any(not isinstance(step_id, str) or not step_id.strip() for step_id in route)):
        raise ValueError("revise_on_rejection requires a writer step ID and at least one gate step ID")
    if pipeline is None:
        raise ValueError("revise_on_rejection requires a supplied or approved pipeline")
    writer, *gates = route
    validate_pipeline(pipeline)
    if not any(step["id"] == writer for step in pipeline["steps"]):
        raise ValueError(f"revise_on_rejection writer {writer!r} is missing from the baseline pipeline")
    return validate_pipeline({"steps": [
        {**step, "revise_on_rejection": gates} if step["id"] == writer else step
        for step in pipeline["steps"]
    ]})


def frozen_weights(manifest, spec):
    """The weights that the specification or the person already fixed, or None when they are still to be designed."""
    if "weights" in spec and manifest.get("weights", spec["weights"]) != spec["weights"]:
        raise ValueError("Explicit weights conflict with the frozen evaluation specification")
    return spec.get("weights", manifest.get("weights"))


# Every top-level key some part of a run reads. Others are kept with the stored manifest and ignored.
MANIFEST_KEYS = frozenset((
    "project", "guide", "metric", "pipeline", "design", "dev", "final", "design_validation", "frozen_controls", "weights",
    "research_features", "joint_search", "rsi_model_search", "optimization_layers", "reference_input_path",
    "regression_checks", "full_score_exception", "frozen_diagnostic", "diagnostic_criteria", "redesign", "few_shot",
    "memory", "step_rewards", "spec_from", "focus_axis", "axis_review", "compare_evaluators", "pipeline_form",
    "prompt_form", "case_slots_per_round", "revise_on_rejection", "meta_modules"))


def unknown_keys(data):
    return sorted(set(data) - MANIFEST_KEYS) if isinstance(data, dict) else []


def validate_manifest(data):
    data = resolve_layers(data)
    if not isinstance(data, dict) or not isinstance(data.get("project"), str) or not data["project"].strip():
        raise ValueError("project must be a nonempty name")
    research_features(data)
    if "joint_search" in data:
        validate_joint_search(data["joint_search"])
    if "rsi_model_search" in data:
        validate_role_search(data["rsi_model_search"])
    if "reference_input_path" in data:
        path = data["reference_input_path"]
        if not isinstance(path, list) or any(not isinstance(k, str) or not k for k in path):
            raise ValueError("reference_input_path must be a list of input object keys")
    if not isinstance(data.get("guide", ""), str) or data.get("metric", "semantic") not in ("exact", "semantic"):
        raise ValueError("provide a text guide and an exact or semantic metric")
    if type(data.get("regression_checks", False)) is not bool:
        raise ValueError("regression_checks must be true or false")
    if data.get("regression_checks") and data.get("metric") != "exact":
        raise ValueError("regression_checks requires an exact metric and labeled cases")
    validate_full_score_exception(data)
    validate_diagnostic(data)
    redesign_config(data)
    few_shot_config(data)
    memory_config(data)
    step_reward_config(data)
    for name in ("spec_from", "focus_axis"):
        if name in data and (not isinstance(data[name], str) or not data[name].strip()):
            raise ValueError(f"{name} must be a nonempty string")
    for name, forms in (("pipeline_form", PIPELINE_FORMS), ("prompt_form", PROMPT_FORMS)):
        if data.get(name, "free") not in forms:
            raise ValueError(f"{name} must be {' or '.join(forms)}")
    for name in ("axis_review", "compare_evaluators"):
        if type(data.get(name, False)) is not bool:
            raise ValueError(f"{name} must be true or false")
    if (data.get("focus_axis", "auto") != "auto" and data.get("metric") == "exact"
            and not research_features(data)["evalgen"]):
        raise ValueError("focus_axis names a scoring sheet ID, and an exact metric without evalgen has no scoring sheet")
    if "meta_modules" in data:
        from .v2 import MODULES  # v2 imports this module
        modules = data["meta_modules"]
        if (not isinstance(modules, list) or not modules or not all(isinstance(name, str) for name in modules)
                or len(set(modules)) != len(modules) or not set(modules) <= MODULES.keys()):
            raise ValueError(f"meta_modules must list distinct modules among: {', '.join(MODULES)}")
    slots = data.get("case_slots_per_round", 1)
    if type(slots) is not int or slots < 1:
        raise ValueError("case_slots_per_round must be a positive integer")
    check_validation(data)
    seen, groups, inputs = set(), {}, {}
    # Held-out validation cases are labelled like design cases and share no ID, source or input with any split.
    for split in ("design", "dev", "final", "design_validation"):
        if split == "design_validation" and split not in data:
            continue
        cases = data.get(split, [])
        if not isinstance(cases, list) or (not cases and split != "design"):
            raise ValueError(f"{split} must contain evaluation cases")
        for case in cases:
            if not isinstance(case, dict) or not {"id", "input"} <= case.keys():
                raise ValueError(f"{split} cases need id and input")
            labelled = split in ("design", "design_validation")
            if "expected" not in case and (labelled or data.get("metric") == "exact" or not data.get("guide", "").strip()):
                raise ValueError(f"{split} case needs a reference for this evaluation")
            check_rejected(case, "design" if labelled else split)
            key = case["id"]
            if not isinstance(key, str) or not key.strip() or key != key.strip() or key in seen:
                raise ValueError(f"invalid or duplicate case id: {key!r}")
            seen.add(key)
            for table, fingerprint in ((groups, digest(case.get("source_id", key))), (inputs, digest(case["input"]))):
                if table is inputs and labelled and "design_validation" in data and table.get(fingerprint) == split:
                    raise ValueError(f"{split} repeats an input under another ID")
                if table.setdefault(fingerprint, split) != split:
                    raise ValueError("same source or input occurs across evaluation splits")
    if not data.get("guide", "").strip() and not data.get("design"):
        raise ValueError("provide a guide or design goldens")
    if "frozen_controls" in data:
        controls = data["frozen_controls"]
        validate_frozen_pool(controls)
        for case in controls:
            if data.get("metric") == "exact" and "expected" not in case:
                raise ValueError("Exact frozen controls need a reference output")
            if case["id"] in seen or digest(case["input"]) in inputs or digest(case.get("source_id", case["id"])) in groups:
                raise ValueError("frozen_controls must use independent case IDs, sources and inputs")
    if data.get("pipeline") is not None:
        validate_pipeline(data["pipeline"])
        if padded := [step["id"] for step in data["pipeline"]["steps"] if step["id"] != step["id"].strip()]:
            raise ValueError(f"step ids must not start or end with spaces: {padded!r}")
        check_held_out_examples(data["pipeline"], data)
    check_held_out_role_cases(data)
    check_validation_project(data)


async def evaluate(call, spec, pipeline, cases):
    async def one(case):
        try:
            result = await execute(call, pipeline, case["input"])
        except PipelineExecutionError as err:
            return {"output": None, "trace": err.trace, "usage": err.usage, "elapsed_seconds": err.elapsed_seconds,
                    "execution_error": str(err), "grade": {"score": 0, "reason": str(err),
                                                           "violations": ["execution_failed"]}}
        except BudgetExceeded as err:
            if not hasattr(err, "trace"):
                raise
            return {"error": str(err), "trace": err.trace, "usage": err.usage, "elapsed_seconds": err.elapsed_seconds}
        try:
            grade = await grade_output(call, spec, case, result["output"], evidence=grading_evidence(result))
        except Exception as error:
            return {**result, **grade_error(error)}
        return {**result, "grade": grade}
    results = await asyncio.gather(*(one(case) for case in cases), return_exceptions=True)
    return {case["id"]: ({"error": str(result), **({"fanout": result.fanout} if hasattr(result, "fanout") else {})}
                         if isinstance(result, Exception) else result)
            for case, result in zip(cases, results)}


def metrics(runs):
    completed = [r for r in runs.values() if r.get("grade", {}).get("score") is not None]
    return {"graded": len(completed), "total": len(runs),
            "mean_score": sum(r["grade"]["score"] for r in completed) / len(completed) if completed else None,
            "task_calls": sum(trace_task_calls(run.get("trace", [])) for run in completed),
            "task_attempts": sum(r["usage"]["calls"] for r in completed),
            "input_tokens": sum(r["usage"]["input_tokens"] for r in completed),
            "output_tokens": sum(r["usage"]["output_tokens"] for r in completed),
            "sum_case_seconds": round(sum(r["elapsed_seconds"] for r in completed), 4)}


READINESS_RANK = {"invalid": 0, "edit": 1, "ready": 2}
# Signals that a candidate is better as a pipeline. Fewer model calls is a cost signal, kept apart.
QUALITY_SIGNALS = ("score", "readiness", "violations", "criteria")


def _unmet(grade):
    return sum(row.get("status") == "unmet" for row in grade.get("assessments", []) if isinstance(row, dict))


def comparison(base, trial):
    """Paired comparison on the same cases.

    A candidate is eligible when no case regresses (score, new violation, readiness) and at least one thing
    improves. A tie in mean score is not a reason to refuse it: a case that becomes ready, a violation that is
    resolved, more scoring criteria met, or fewer model calls each count. Readiness, violations and criteria
    are counted only on cases whose grading input (output and execution evidence) changed, so a regrade of an
    identical input cannot pass for a gain.
    """
    pairs, unchanged = {}, set()
    for key, before in base.items():
        after = trial[key]
        if "error" in before or "error" in after:
            pairs[key] = {"error": after.get("error", before.get("error"))}
            continue
        if (same_output(before["output"], after["output"])
                and same_output(grading_evidence(before), grading_evidence(after))):
            unchanged.add(key)
        a, b = before["grade"], after["grade"]
        if a["score"] is None or b["score"] is None:
            pairs[key] = {"rubric_gaps": [*a.get("rubric_gaps", []), *b.get("rubric_gaps", [])],
                          "evidence_gaps": [*a.get("evidence_gaps", []), *b.get("evidence_gaps", [])],
                          "before": before["output"], "after": after["output"]}
            continue
        if "applicable" in a and "applicable" in b and set(a["applicable"]) != set(b["applicable"]):
            # Weighted scores of one input are comparable only over the same criteria.
            pairs[key] = {"rubric_gaps": ["The grader applied different criteria to two outputs of the same input."],
                          "evidence_gaps": [], "before": before["output"], "after": after["output"]}
            continue
        if "applicable" in a and "applicable" in b and a["score"] != b["score"] and key in unchanged:
            pairs[key] = {"rubric_gaps": ["An unchanged output received different weighted scores."],
                          "evidence_gaps": [], "before": before["output"], "after": after["output"]}
            continue
        old, new = readiness(a), readiness(b)
        # A crashed baseline had no output to grade: what the grader finds in the first output is no regression.
        extra = [] if "execution_failed" in a["violations"] else [v for v in b["violations"] if v not in a["violations"]]
        pairs[key] = {"delta": score_delta(a["score"], b["score"]), "new_violations": extra,
                      "resolved_violations": [v for v in a["violations"] if v not in b["violations"]],
                      "readiness_before": old, "readiness_after": new,
                      "readiness_regressed": READINESS_RANK[new] < READINESS_RANK[old],
                      "unmet_before": _unmet(a), "unmet_after": _unmet(b),
                      "before": before["output"], "after": after["output"]}
    complete = all("delta" in p for p in pairs.values())
    quality = round(sum(p.get("delta", 0) for p in pairs.values()) / len(pairs), 9)
    baseline_metrics, candidate_metrics = metrics(base), metrics(trial)
    calls = candidate_metrics["task_calls"]
    trace_complete = all("trace" in run for runs in (base, trial) for run in runs.values())
    fewer_calls = trace_complete and calls < baseline_metrics["task_calls"]
    safe = complete and all(p["delta"] >= 0 and not p["new_violations"] and not p["readiness_regressed"] for p in pairs.values())
    changed = [p for key, p in pairs.items() if "delta" in p and key not in unchanged]
    readiness_gain = sum(READINESS_RANK[p["readiness_after"]] - READINESS_RANK[p["readiness_before"]] for p in changed)
    resolved = sum(len(p["resolved_violations"]) for p in changed)
    criteria_gain = sum(p["unmet_before"] - p["unmet_after"] for p in changed)
    improvements = [name for name, gained in (("score", quality > 0), ("readiness", readiness_gain > 0),
                                              ("violations", resolved > 0), ("criteria", criteria_gain > 0),
                                              ("fewer_calls", fewer_calls)) if gained] if safe else []
    return {"pairs": pairs, "mean_gain": quality if complete else None, "task_calls": calls,
            "baseline_metrics": baseline_metrics, "candidate_metrics": candidate_metrics,
            "readiness_gain": readiness_gain, "resolved_violations": resolved, "criteria_gain": criteria_gain,
            "improvements": improvements, "eligible": bool(improvements)}


def selection_rank(key, result):
    """Order eligible candidates: mean score first, then the tie signals, then fewer model calls."""
    return (result["mean_gain"], result.get("readiness_gain", 0), result.get("resolved_violations", 0),
            result.get("criteria_gain", 0), -result["task_calls"], key)


# The optimizer's replaceable selection code (v2). It runs in the code-step sandbox, sees only these numbers for
# the candidates that already passed every eligibility check, and may answer only with one of their IDs.
POLICY_FIELDS = ("mean_gain", "readiness_gain", "resolved_violations", "criteria_gain", "task_calls")
DEFAULT_POLICY = (Path(__file__).parent / "policies/selection.py").read_text(encoding="utf-8")


def policy_rows(keys, results):
    rows = []
    for key in sorted(keys):
        result = results[key]["comparison"]
        rows.append({"id": key, **{field: result.get(field, 0) for field in POLICY_FIELDS},
                     "improvements": result["improvements"],
                     "improved_cases": sum(pair.get("delta", 0) > 0 for pair in result["pairs"].values()),
                     "pipeline_chars": len(json.dumps(results[key]["pipeline"], ensure_ascii=False, sort_keys=True))})
    return rows


async def policy_choice(source, rows):
    chosen = await run_policy(source, rows)
    if not isinstance(chosen, str) or chosen not in [row["id"] for row in rows]:
        raise CodeStepError("selection code must return the id of one offered candidate")
    return chosen


async def rescore_outputs(call, spec, dev, arms):
    """Share fresh blind grades between arms with identical grading inputs."""
    cases = {case["id"]: case for case in dev}
    exact = spec["metric"] == "exact"

    def grading_input(run):
        return run["output"], None if exact else grading_evidence(run)

    frozen = {}
    for arm in arms.values():
        for key, run in arm["runs"].items():
            if "output" in run and "execution_error" not in run:
                data = grading_input(run)
                frozen[key, digest(data)] = data
    grades = await asyncio.gather(*(grade_output(call, spec, cases[key], value, evidence=evidence)
                                    for (key, _), (value, evidence) in frozen.items()), return_exceptions=True)
    scored = dict(zip(frozen, grades))
    updated = {}
    for arm_id, arm in arms.items():
        runs = {}
        for key, run in arm["runs"].items():
            if "execution_error" in run or "output" not in run:
                runs[key] = run
                continue
            row = {k: v for k, v in run.items() if k not in {"grade", "error", "grade_rejection"}}
            grade = scored[key, digest(grading_input(run))]
            if isinstance(grade, Exception):
                row.update(grade_error(grade))
            else:
                row["grade"] = grade
            runs[key] = row
        updated[arm_id] = {"pipeline": arm["pipeline"], "runs": runs}
    return updated


def stagnant_rounds(cp):
    """Rounds of earlier v2 phases that the current round continues without any change.

    A new phase restarts `rounds`. Counting these rounds keeps an unchanged phase from re-diagnosing the same cases
    first. Only the latest contiguous rounds count: from this pipeline and rubric, under the same policy versions,
    without improvement. Any adoption, rollback, new pipeline or rubric revision ends the chain.
    """
    state = cp.get("v2")
    if not state:
        return []
    pipeline, rubric = digest(cp["pipeline"]), cp["spec"].get("rubric_version", 1)
    versions = {name: row["version"] for name, row in state.get("policies", {}).items()}

    def unchanged(rd):
        return (rd.get("exploration_baseline") == pipeline and rd.get("selected") in (None, pipeline)
                and not rd.get("improved") and rd.get("rubric_version", 1) == rubric)

    found = []
    if not all(map(unchanged, cp["rounds"])):
        return found
    for phase in reversed([row for row in state.get("phases", []) if "round_log" in row]):
        if phase.get("policy_versions") != versions:
            break
        for rd in reversed(phase["round_log"]):
            if not unchanged(rd):
                return found
            found.append(rd)
    return found


def exploration_queue(dev, cp, limit, focus=None, *, failures_first=False):
    """Give previously unscheduled cases a turn before repeating a case.

    Among cases that have waited equally long, those failing the focus criterion go first. In v2, the turns of
    earlier phases count while nothing has changed since (stagnant_rounds). With `failures_first` (v2) every
    unresolved case goes before any ready one; v1 keeps the plain turn order.
    """
    prior = {case["id"]: [] for case in dev}
    earlier = stagnant_rounds(cp)
    for previous in [*earlier, *cp["rounds"]]:
        for row in previous["cases"]:
            if row["case_id"] in prior and row["route"] not in {"unscheduled", "scope_hold"}:
                prior[row["case_id"]].append(row)

    def priority(case):
        key = case["id"]
        rows = prior[key]
        ready = readiness(cp["runs"][key]["grade"]) == "ready"
        # Carrying over a failed attempt must not put an unseen success ahead of the only remaining failure.
        return (failures_first and ready, len(rows), focus is not None and not fails_axis(cp["runs"][key], focus), ready,
                sum(bool(row.get("repair_attempted")) for row in rows))

    return sorted(dev, key=priority)[:limit]


async def pair_checks(call, spec, cases, base, trial):
    checks = await asyncio.gather(*(verify_pair(call, spec, case, base[case["id"]], trial[case["id"]])
                                   for case in cases))
    return dict(zip((c["id"] for c in cases), checks))


def quality_failures(split, runs):
    failures = []
    for key, run in runs.items():
        label = readiness(run["grade"]) if "grade" in run else "unscorable"
        if run.get("execution_error") or label != "ready":
            failures.append(f"{split}/{key}: {label}")
    return failures


def checkpoint_pool(dev, cp):
    """Export observed dev outputs, including local probes that failed R8, for selector research."""
    arms = {"initial": {"runs": cp["initial_dev"]}}
    for rd in iter_rounds(cp):
        for key, arm in rd["candidates"].items():
            arms[f"r{rd['round']}-candidate-{key}"] = arm
        withheld_outputs = (rd.get("composition") or {}).get("frozen_outputs", {})
        if withheld_outputs:
            arms[f"r{rd['round']}-withheld-composition"] = {"runs": {k: {"output": v} for k, v in withheld_outputs.items()}}
        for row in rd["cases"]:
            probe = row.get("probe", {})
            if "output" in probe:
                name = f"r{rd['round']}-probe-{row['case_id']}"
                arms[name] = {"runs": {row["case_id"]: probe}}
    return freeze_development_pool(dev, arms)


def _collect_cases(current, update):
    """Case results accumulate within a round; writing None starts the next round empty."""
    return [] if update is None else [*(current or []), *update]


class GraphState(TypedDict, total=False):
    checkpoint: dict
    # One entry per case subgraph that finished in the current round's fan-out.
    case_results: Annotated[list, _collect_cases]
    # What every case of the round shares: recalled lessons and the fitted step rewards.
    round_context: dict
    # The reviewer's latest answer to the approval interrupt, and why it was refused if it was.
    decision: str | None
    decision_error: str | None


MAX_ROUNDS = 10
DEFAULT_PATIENCE = 2


UNVERIFIED_FOR_BUDGET = "Insufficient requests for candidate verification."


# What one case's item repair sends besides its overview and routing decision: a lens report, R4 and R5 for its
# finding, R6's plan, the plan review, R7's patch and R8's audit. Its probe may reuse every model output.
ITEM_REPAIR = 7


def candidate_floor(manifest, cp, active, *, carried=False):
    """The fewest requests beyond an overview and a routing decision per scheduled case that any way to a candidate
    needs. An item repair needs ITEM_REPAIR, one more for textgrad's upstream diagnosis when every case's trace has an
    observed ancestor of its last step, one less when memory may reuse a patch, and at least what the cheapest case
    that produced a candidate in an earlier round of this run needed. A redesign needs the diagnosis up to R6's plan
    for one confirmed finding (4), the R7 design and one more request per active case. Worked examples need the
    design cases' runs unless they are cached for this pipeline. A step search or a carried repair needs none."""
    spec, pipeline = cp["spec"], cp["pipeline"]
    if carried or (manifest.get("joint_search") and not locked(cp)):
        return 0
    features = spec.get("research_features", {})
    runs = [cp["runs"].get(case["id"], {}) for case in active]
    item = (ITEM_REPAIR + int(bool(features.get("textgrad")) and all(
                "output" in run and "trace" in run and upstream_rows(pipeline, run) for run in runs))
            - int(bool((memory_config(manifest) or {}).get("reuse_repairs"))))
    used = [rd["case_requests"][row["case_id"]] - 2 for rd in iter_rounds(cp) for row in rd["cases"]
            if row.get("candidate") is not None and row["case_id"] in rd.get("case_requests", {})]
    floors = [max([item, *([min(used)] if used else [])])]
    if not locked(cp):
        per_case = case_cost(spec, pipeline)
        if redesign_config(manifest) and not structure_locked(spec):
            floors.append(5 + len(active) * (case_cost(spec, pipeline, spare=1, floor=1) - per_case))
        design = manifest.get("design", [])
        if (few_shot_config(manifest) and design and target_steps(pipeline, [])
                and any(falls_short(run) for run in runs)):
            cached = (cp.get("design_runs") or {}).get("pipeline_id") == digest(pipeline)
            floors.append(0 if cached else len(design) * per_case)
    return min(floors)


def round_reserve(manifest, cp, queued=None, *, carried=False):
    """Requests that must remain for a round to start, or None when no case can be scheduled. A round is worth
    starting only if a candidate it finds can be adopted: an overview and a routing decision per scheduled case, the
    cheapest way to a candidate (candidate_floor), the candidate's development run and blind pair checks, a grade
    spare, and the final evaluation that compares it with the initial pipeline. The candidate is counted at the
    current pipeline's size. rsi.v2 asks it too before it buys a policy proposal for the next phase."""
    dev = manifest["dev"]
    held = cp.get("held_scopes", [])
    active = [case for case in dev if case.get("scope") not in held] if held else dev
    if queued is None:
        queued = min(manifest.get("case_slots_per_round", len(dev)), len(active))
    if not queued:
        return None
    spec, semantic = cp["spec"], int(cp["spec"]["metric"] == "semantic")
    final = final_evaluation_cost(manifest, spec, cp["initial"], cp["pipeline"], traced_runs(cp), compared=True)
    return (final + semantic + 2 * queued + candidate_floor(manifest, cp, active, carried=carried)
            + len(active) * case_cost(spec, cp["pipeline"]) + 2 * len(dev) * semantic)


def build_graph(call, manifest, store, run_id, approved, max_rounds, *, checkpointer=None, patience=DEFAULT_PATIENCE,
                policies=None, dev_only=False, weighted=False):
    """Each completed node commits its entire boundary before scheduling the next.

    The last three options belong to v2 (rsi.v2): `policies` maps composition, planning and selection
    to the code that decides there, run in the sandbox (without it the built-in v1 decisions apply),
    `dev_only` ends the graph where final verification would start, and `weighted` freezes criterion weights.

    With a checkpointer the graph ends in an approval node that pauses for a person's decision
    (interrupt) and is resumed with Command(resume="approve" | "hold" | "reject") on the same thread.
    Without one it stops at review and the decision is recorded through the store alone.
    """
    manifest = resolve_layers(manifest)
    if type(max_rounds) is not int or not 1 <= max_rounds <= MAX_ROUNDS:
        raise ValueError(f"max_rounds must be between 1 and {MAX_ROUNDS}")
    if type(patience) is not int or patience < 1:
        raise ValueError("patience must be a positive number of rounds")
    dev = manifest["dev"]

    joint = manifest.get("joint_search")
    if joint is not None:
        validate_joint_search(joint)
    call = ReservedCalls(guard_task_profiles(call, manifest, approved))
    lesson_limit = (memory_config(manifest) or {"limit": 0})["limit"]

    def compare_outputs(base, runs):
        result = comparison(base, runs)
        return apply_cost_objective(result, base, runs) if joint else result

    def commit(cp, phase, **updates):
        next_cp = {**cp, **updates, "phase": phase}
        store.save(run_id, next_cp)
        return {"checkpoint": next_cp}

    def save_rejections(cp, arms):
        records = [{"phase": cp["phase"], "arm": arm, **run["grade_rejection"]}
                   for arm, runs in arms.items() for run in runs.values() if "grade_rejection" in run]
        if records:
            cp = {**cp, "grade_rejections": [*cp.get("grade_rejections", []), *records]}
            store.save(run_id, cp)
        return cp

    async def specify(state):
        pipeline = baseline_pipeline(manifest, approved)
        guide, examples = manifest.get("guide", ""), manifest.get("design", [])
        features = research_features(manifest)
        r1_input = {"guide": guide}
        if features["evalgen"]:
            r1_input["research_features"] = {"evalgen": True}
        metric = manifest.get("metric", "semantic")
        frozen, contrast = None, None
        designed = pipeline is None
        # v2 judges design patterns only where a scoring sheet grades the preferences; v1 keeps judging them.
        judge = metric == "semantic" or features["evalgen"] or not weighted
        # v2 judges for a pipeline still to be designed once R7 returned it, when there is a pattern to judge.
        later, defer = weighted and designed and judge, False
        validation = manifest.get("design_validation")
        if "spec_from" in manifest:
            # Runs that are to be compared must be graded by the same criteria, so R1/R2 are not asked again.
            frozen = frozen_criteria(store.get(manifest["spec_from"]), guide, metric, examples, validation)
            r1, r2 = frozen, frozen
        elif weighted and not examples:
            # v2 without design cases: no analyst output for R2 to ground a preference or a weight in.
            r1, r2 = await call("R1", r1_input), {"preferences": []}
        else:
            # One analyst for every input shape: strengths from the accepted answers, differences where a case
            # also carries rejected outputs. What the design cases hold decides what comes back.
            r1_call = asyncio.ensure_future(call("R1", r1_input))

            async def reserve():
                """Requests the run still needs once R1/R2 are done, kept from the optional judging passes.

                v1 counts a pipeline still to be designed at its minimum: one grade per case. v2 judges for it after R7
                returned it (`defer`), so its real steps are counted and the checks and facts before R7 are spent.
                Retried requests are not counted. R1 runs alongside R2, and a client may charge it, or its retries,
                before it returns, so the count waits for R1 and reads the remaining requests only then.
                """
                await r1_call
                known = pipeline or {"steps": []}
                sheet = {"metric": metric}
                facts = features["finesure"] and 1 + sum("reference" in case or "reference_input_path" in manifest
                                                          for case in dev)
                semantic = metric == "semantic"
                return (int(weighted and semantic and manifest.get("weights") is None)
                        + (0 if defer else int(features["evalgen"]) + facts) + int(pipeline is None)
                        + int(bool(manifest.get("axis_review")) and semantic)
                        + len(dev) * case_cost(sheet, known) + final_evaluation_cost(manifest, sheet, known, known))

            r1, (rows, contrast) = await asyncio.gather(
                r1_call, induce(call, examples, validation, reserve=reserve, judge=judge and not later))
            r2 = {"preferences": rows}
            defer = later and bool(candidates(rows))
            if later and not defer:
                # Nothing to grade: the record is completed now, and R7 sees the final sheet and weights as before.
                await confirm(call, rows, contrast, examples, validation, reserve=reserve)
        if not isinstance(r1.get("requirements"), list) or not isinstance(r2.get("preferences"), list):
            raise ValueError("R1/R2 returned invalid lists")
        spec = {"guide": guide, "requirements": r1["requirements"], "preferences": r2["preferences"],
                "metric": metric, "rubric_version": 1, "research_features": features,
                **({"pipeline_form": "preserve"} if manifest.get("pipeline_form") == "preserve" else {})}
        if frozen is not None:
            spec.update({k: v for k, v in frozen.items() if k not in ("requirements", "preferences")})
            spec["frozen_from"] = {"run_id": manifest["spec_from"], "rubric_version": spec["rubric_version"]}
        if "full_score_exception" in manifest:
            spec["full_score_exception"] = manifest["full_score_exception"]
        if "reference_input_path" in manifest:
            spec["reference_input_path"] = manifest["reference_input_path"]
        if "frozen_diagnostic" in manifest:
            spec.update(frozen_diagnostic=manifest["frozen_diagnostic"], diagnostic_criteria=manifest["diagnostic_criteria"])
        if features["evalgen"] and "evalgen_verifications" not in spec:
            spec = await async_verify_checks(call, spec)
        case_facts, fact_errors = {}, {}
        if features["finesure"]:
            try:
                spec["required_facts"] = await extract_required_facts(call, guide)
            except (ValueError, RuntimeError, OSError) as error:
                spec.update(required_facts=[], required_facts_error=str(error))
            sourced = [case for case in dev if "reference" in case or "reference_input_path" in manifest]
            facts = await asyncio.gather(*(extract_case_facts(call, guide, case, manifest.get("reference_input_path"))
                                           for case in sourced), return_exceptions=True)
            for case, result in zip(sourced, facts):
                if isinstance(result, Exception):
                    fact_errors[case["id"]] = str(result)
                else:
                    case_facts[case["id"]] = result

        def score_sheet():
            if spec["metric"] == "semantic":
                spec["scoring_sheet"] = build_scoring_sheet(spec)
            elif features["evalgen"]:
                try:
                    spec["scoring_sheet"] = build_scoring_sheet(spec)
                except ValueError as error:
                    spec["evalgen_error"] = str(error)

        async def weigh():
            # Weighed once, on the sheet the run is graded by.
            if spec["metric"] == "semantic" and weighted:
                known = pipeline or {"steps": []}
                need = (int(designed and not defer) + int(bool(manifest.get("axis_review")))
                        + len(dev) * case_cost(spec, known) + final_evaluation_cost(manifest, spec, known, known))
                spec["weights"] = await item_weights(call, spec, frozen_weights(manifest, spec), examples, reserve=need)

        score_sheet()
        if not defer:
            await weigh()
        if "focus_axis" in manifest:
            pick_focus(axis_scores(spec, {}), manifest["focus_axis"])
        if designed:
            # With `defer`, R7 designs from the criteria as R2 proposed them, none yet required and none weighed.
            proposal = await call("R7", {"mode": "initial", "spec": spec, "examples": examples})
            pipeline = proposal["pipeline"]
        validate_pipeline(pipeline)
        await verify_new_code(None, pipeline, require_tests=designed)
        if defer:
            # Judged only now, so the reserve counts the requests of the pipeline R7 designed.
            await confirm(call, spec["preferences"], contrast, examples, validation, reserve=reserve)
            score_sheet()
            await weigh()
        if contrast is not None and "validation" in contrast:
            # Which held-out cases confirmed the required patterns, as a digest only.
            contrast["validation"]["fingerprint"] = digest(manifest["design_validation"])
        # A criteria review carried over by spec_from is not repeated.
        reviewing = manifest.get("axis_review") and metric == "semantic" and "axis_review" not in spec
        return commit(state["checkpoint"], "axis_review" if reviewing else "baseline", spec=spec, initial=pipeline,
                      pipeline=pipeline, rounds=[], case_required_facts=case_facts, case_fact_errors=fact_errors,
                      **({"contrast": contrast} if contrast and examples else {}))

    async def axis_review(state):
        """Review the scoring sheet itself once. The verdicts are advisory and never change the sheet."""
        cp = state["checkpoint"]
        report = await review_axes(call, cp["spec"], manifest.get("design", []))
        return commit(cp, "baseline", spec={**cp["spec"], "axis_review": report})

    async def baseline(state):
        cp = state["checkpoint"]
        runs = await evaluate(call, cp["spec"], cp["pipeline"], dev)
        failures = {key: row["error"] for key, row in runs.items() if "error" in row}
        if failures:
            save_rejections(cp, {"baseline": runs})
            raise ValueError(f"baseline incomplete: {failures}")
        return commit(cp, "learn_checks" if manifest.get("regression_checks") else "swarm", runs=runs, initial_dev=runs)

    async def learn_checks(state):
        """Learn advisory regression checks from the labeled cases and the baseline's mismatches, in code."""
        cp = state["checkpoint"]
        runs = cp["runs"]
        report = learn_regression_checks(manifest.get("design", []), dev, runs)
        return commit(cp, "swarm", regression_checks={**report, "baseline_failures": regression_failures(report["checks"], dev, runs)})

    async def run_pipeline(pipeline, case_input, **options):
        return await execute(call, pipeline, case_input, **options)

    case_graph = build_case_graph(call, run_pipeline, lesson_limit)

    def active_cases(cp):
        """Development cases whose rubric scope is not waiting on a person."""
        held = cp.get("held_scopes", [])
        return [case for case in dev if case.get("scope") not in held] if held else dev

    def round_focus(cp):
        return pick_focus(axis_scores(cp["spec"], cp["runs"]), manifest.get("focus_axis"))

    slots = manifest.get("case_slots_per_round", len(dev))

    def final_cost(cp, pipeline=None):
        return final_evaluation_cost(manifest, cp["spec"], cp["initial"], pipeline or cp["pipeline"], traced_runs(cp))

    def exploration_reserve(cp):
        return final_cost(cp) + int(cp["spec"]["metric"] == "semantic")

    def fits_round(cp, queued=None, carried=False):
        needed = round_reserve(manifest, cp, queued, carried=carried)
        return needed is not None and call.total_remaining >= needed

    def reserve_final(node, *, preserve_audit=False):
        async def run(state):
            cp = state["checkpoint"]
            token = request_reserve.set(exploration_reserve(cp) if preserve_audit else final_cost(cp))
            try:
                return await node(state)
            finally:
                request_reserve.reset(token)
        return run

    async def swarm(state):
        """Prepare what the round's cases share. The cases themselves run as parallel subgraphs."""
        cp = state["checkpoint"]
        if (policies is not None and "v2" in cp and cp["spec"]["metric"] == "exact" and not joint
                and not llm_steps(cp["pipeline"]) and not cp["spec"].get("frozen_diagnostic") and not cp.get("held_scopes")
                and all(is_ready(run) and run_score(run) == 1 for run in cp["runs"].values())):
            # Every development case already matches its reference, and no model step leaves a cost to search or
            # an audit to run: a round could only re-diagnose solved cases. The phase ends as goal_reached.
            return {**commit(cp, "finalize"), "round_context": None}
        ranked = exploration_queue(active_cases(cp), cp, len(dev), round_focus(cp), failures_first=policies is not None)
        carried = carry_repairs(cp, ranked, slots) if policies else {}
        queue = [c["id"] for c in ranked[:slots]]
        if carried:
            covered = {source["case"]["case_id"] for source in carried.values()}
            # Fill a freed slot only with another failure. Do not add a diagnosis of a solved case.
            extra = [c["id"] for c in ranked[slots:] if not is_ready(cp["runs"][c["id"]])]
            queue = [key for key in queue if key not in covered] + extra[:len(covered)]
        if not fits_round(cp, len(queue), bool(carried)):
            return {**commit(cp, "finalize", stop_reason="insufficient_exploration_budget"), "round_context": None}
        # Fit local step rewards to the trials measured so far (none exist in the first round).
        token = request_reserve.set(exploration_reserve(cp) + 2 * len(queue))
        try:
            rewards, reward_report = await learn_step_rewards(call, cp, manifest)
        finally:
            request_reserve.reset(token)
        scores = await score_traces(rewards, {key: cp["runs"][key] for key in queue}) if rewards else {}
        experience, withheld = recall_checked(store, run_id, manifest)
        return {"case_results": None,
                "round_context": {"experience": experience, "memory_withheld": withheld, "rewards": rewards,
                                  "reward_report": reward_report, "step_scores": scores, "queue": queue,
                                  "carried": carried}}

    def fan_out(state):
        """One Send per scheduled case; a round with no scheduled case goes straight to collection."""
        cp, context = state["checkpoint"], state["round_context"]
        if cp["phase"] == "finalize":
            return final_stage
        # What earlier rounds measured is the same for every case; only the case's own row differs.
        earlier = []
        for previous in cp["rounds"]:
            counterexamples = [{"case_id": case_id, **pair} for entry in previous["candidates"].values()
                               for case_id, pair in entry["comparison"]["pairs"].items()
                               if pair.get("delta", 0) < 0 or pair.get("new_violations")]
            earlier.append(({"round": previous["round"], "counterexamples": counterexamples, "selected": previous["selected"],
                             "rubric_version": previous.get("rubric_version", 1)},
                            {row["case_id"]: {k: v for k, v in row.items() if k != "planning_policy"}
                             for row in previous["cases"]}))
        by_id = {case["id"]: case for case in dev}
        sends = []
        for key in context["queue"]:
            case = by_id[key]
            history = [{"round": shared["round"], "own": rows[key], **{k: v for k, v in shared.items() if k != "round"}}
                       for shared, rows in earlier]
            sends.append(Send("case", {
                "spec": cp["spec"], "case": case, "base": cp["pipeline"], "baseline_run": cp["runs"][key],
                "history": history, "remaining": max(0, call.remaining - exploration_reserve(cp)),
                "request_reserve": exploration_reserve(cp),
                "case_facts": cp.get("case_required_facts", {}).get(key),
                "fact_extraction_error": cp.get("case_fact_errors", {}).get(key),
                "experience": context["experience"], "step_rewards": context["step_scores"].get(key),
                "regression_checks": cp.get("regression_checks", {}).get("checks", []),
                **({"planning_policy": policies["planning"]} if policies else {}),
                "result": new_case_result(case)}))
        return sends or "collect"

    async def case(payload):
        """Run one case's experiment subgraph. A crash becomes an error result, not a lost round."""
        token, count = request_reserve.set(payload.get("request_reserve", 0)), [0]
        counted = case_requests.set(count)
        try:
            result = (await case_graph.ainvoke(payload))["result"]
        except Exception as error:  # noqa: BLE001 - the other cases of the round still count.
            result = {"case_id": payload["case"]["id"], "candidate": None, "items": [], "route": "error",
                      "repair_attempted": False, "reason": str(error)}
        finally:
            case_requests.reset(counted)
            request_reserve.reset(token)
        return {"case_results": [{**result, "requests": count[0]}]}

    async def collect(state):
        cp, context = state["checkpoint"], state["round_context"]
        by_id = {result["case_id"]: {k: v for k, v in result.items() if k != "requests"}
                 for result in state.get("case_results") or []}
        used = {result["case_id"]: result["requests"] for result in state.get("case_results") or []}
        outcomes = []
        for case in dev:
            result = by_id.get(case["id"], {"case_id": case["id"], "candidate": None, "items": [],
                               "route": "unscheduled", "repair_attempted": False, "repair_outcome": "unattempted",
                               "reason": "이번 회차의 케이스 탐색 슬롯을 다른 사례에 배정했습니다."})
            if case.get("scope") in cp.get("held_scopes", []):
                result = {**result, "route": "scope_hold", "reason": "이 범위의 채점 기준은 사람의 판단을 기다립니다."}
            if cp["spec"].get("frozen_diagnostic") and result.get("items"):
                result["diagnostic_output_digest"] = digest(cp["runs"][case["id"]]["output"])
            if result.get("candidate") is not None:
                result["repair_origin"] = {"parent": cp["pipeline"], "before_output": cp["runs"][case["id"]]["output"],
                                           "candidate_id": digest(result["candidate"]),
                                           "rubric_version": cp["spec"].get("rubric_version", 1)}
            outcomes.append(result)
        return {**commit(cp, "compare", cases=outcomes, case_requests=used, step_rewards=context["rewards"],
                         **({"carried_repairs": context["carried"]} if context.get("carried") else {}),
                         **({"memory_withheld": context["memory_withheld"]} if context.get("memory_withheld") else {}),
                         step_reward_report=context["reward_report"]), "case_results": None}

    async def compare(state):
        cp = state["checkpoint"]
        plans = {}
        for result in cp["cases"]:
            candidate = result.get("candidate")
            if candidate is not None and candidate != cp["pipeline"]:
                plans[digest(candidate)] = candidate
        active = active_cases(cp)
        base = {case["id"]: cp["runs"][case["id"]] for case in active}
        async def one(plan):
            runs = await evaluate(call, cp["spec"], plan, active)
            return {"pipeline": plan, "runs": runs, "comparison": compare_outputs(base, runs)}

        results = dict(zip(plans, await asyncio.gather(*(one(plan) for plan in plans.values()))))
        if not joint:
            return commit(cp, "compose", candidates=results)

        search = {"variants": {}, "more_variants": False}
        if cp.get("held_scopes") or cp["spec"].get("frozen_diagnostic"):
            search["skipped"] = "Profile trials require an unrestricted development evaluation."
        else:
            parents = [cp["pipeline"], *plans.values()]
            default = getattr(call, "role_parameters", {}).get("TASK", getattr(call, "default_parameters", None))
            seen = {effective_id(parent, default, digest) for parent in [cp["initial"], *parents]}
            for rd in iter_rounds(cp):
                seen.update(effective_id(arm["pipeline"], default, digest) for arm in rd["candidates"].values())
                seen.update(origin["effective_id"] for origin in rd.get("joint_search", {}).get("variants", {}).values())
            limit = joint["max_candidates"]
            options = (parents, joint["profiles"], default, seen, limit + 1, digest)
            if layer_enabled(manifest, "cognify"):
                search["strategy"] = "cognify_hierarchical"
                variants = hierarchical_variants(*options, results)
            else:
                variants = profile_variants(*options)
            by_case = {case["id"]: case for case in active}
            for i, (key, plan, origin) in enumerate(variants):
                if i == limit:
                    search["more_variants"] = True
                    break
                audit_count = sum((case.get("repair_origin") or {}).get("candidate_id") == origin["parent"]
                                  for case in cp["cases"])
                if left(call, reserve=final_cost(cp, plan)) < len(active) * case_cost(cp["spec"], plan) + audit_count:
                    search["skipped"] = "Insufficient remaining requests for the trial and final verification."
                    break
                search["variants"][key] = origin
                arm = await one(plan)
                # A different TASK profile changes the audited repair. Recheck each originating contract.
                audits = {}
                for case in cp["cases"]:
                    if (case.get("repair_origin") or {}).get("candidate_id") != origin["parent"]:
                        continue
                    case_id = case["case_id"]
                    run = arm["runs"][case_id]
                    try:
                        if "error" in run or "execution_error" in run:
                            raise ValueError("Profile trial failed on the repair's originating case")
                        audit = await review_repair(call, cp["spec"], by_case[case_id], cp["pipeline"], plan,
                                                    base[case_id]["output"], run["output"], case,
                                                    before_trace=base[case_id].get("trace", ()),
                                                    after_trace=run.get("trace", ()),
                                                    profile_trial={"step_id": origin["step_id"],
                                                                   "parameters": origin["parameters"]},
                                                    regression_checks=cp.get("regression_checks", {}).get("checks", ()))
                    except (ValueError, RuntimeError, KeyError, TypeError, OSError) as err:
                        audit = {"passed": False, "reason": str(err)}
                    audits[case_id] = audit
                if audits:
                    origin["repair_audits"] = audits
                if all(audit["passed"] for audit in audits.values()):
                    results[key] = arm
                else:
                    origin["rejected_comparison"] = arm["comparison"]
        return commit(cp, "compose", candidates=results, joint_round=search)

    async def compose(state):
        cp = dict(state["checkpoint"])
        carried = cp.pop("carried_repairs", None)
        if cp.get("held_scopes"):
            return commit(cp, "redesign", composition={"status": "skipped", "reason": "Shared rubric on hold"})
        report, extra = await compose_candidate(call, cp, dev, evaluate, review_repair, digest, compare_outputs,
                                                regression_checks=cp.get("regression_checks", {}).get("checks", ()),
                                                policy=policies["composition"] if policies else None, carried=carried)
        return commit(cp, "redesign", composition=report, candidates={**cp["candidates"], **extra})

    async def redesign(state):
        """Propose one whole-pipeline candidate when item repairs cannot express the needed change."""
        cp = state["checkpoint"]
        if structure_locked(cp["spec"]):
            return commit(cp, "few_shot", redesign={"status": "skipped", "reason": "The pipeline structure is locked."})
        active = active_cases(cp)
        recalled, withheld = recall_checked(store, run_id, manifest)
        lessons = select_lessons(recalled, (), lesson_limit, kinds=("redesign", "few_shot"))
        report, extra = await redesign_candidate(call, cp, manifest, active, evaluate, digest, compare_outputs,
                                                 experience=lessons)
        # Both recalls of a round read the same window of lessons; the round reports the larger count.
        return commit(cp, "few_shot", redesign=report, candidates={**cp["candidates"], **extra},
                      **({"memory_withheld": withheld} if withheld > cp.get("memory_withheld", 0) else {}))

    async def few_shot(state):
        """Try the current pipeline with worked examples taken from the design split."""
        cp = state["checkpoint"]
        active = active_cases(cp)
        report, extra, design_runs = await few_shot_candidate(call, cp, manifest, active, evaluate, digest, compare_outputs)
        return commit(cp, "audit_rubric", few_shot=report, design_runs=design_runs,
                      candidates={**cp["candidates"], **extra})

    async def audit_rubric(state):
        cp = state["checkpoint"]
        active = active_cases(cp)
        new_spec, report = await audit(call, cp["spec"], manifest.get("design", []), active, cp["runs"],
                                      {k: r["runs"] for k, r in cp["candidates"].items()}, cp["cases"])
        if report["status"] == "error" and call.remaining > 0:
            # Resume at the audit with the same saved outputs on transient/invalid responses.
            commit(cp, "audit_rubric", rubric_audit=report)
            raise ValueError(f"rubric audit incomplete: {report['reason']}")
        if cp.get("held_scopes"):
            # An independent scope may still be investigated, but a new sampling round
            # cannot settle an outstanding human-policy question or release the shared plan.
            prior = cp["rounds"][-1]["rubric_audit"]
            issues = [*prior["unresolved"], *report["unresolved"]]
            blocked = "error" if report["status"] == "error" else "unresolved"
            report = {**report, "diagnostic_status": report["status"], "status": blocked,
                      "unresolved": issues, "reason": "공통 파이프라인의 미해결 채점 기준을 유지합니다.",
                      "version_after": cp["spec"].get("rubric_version", 1)}
            new_spec = cp["spec"]
        if report["status"] == "revised" and "weights" in cp["spec"]:
            # Frozen weights cover exactly the initial criteria, so a new criterion waits for a person.
            report = {**report, "status": "unresolved", "proposed_version": report["version_after"],
                      "version_after": report["version_before"], "unresolved": report.get("unresolved", []),
                      "reason": "The weighted evaluation specification is frozen; the proposed criterion needs a person's decision."}
            new_spec = cp["spec"]
        phase = "rescore" if report["status"] == "revised" else "verify_evaluator"
        return commit(cp, phase, rubric_audit=report, proposed_spec=new_spec)

    async def rescore(state):
        cp = state["checkpoint"]
        # Reopen old alternatives as well: a winner under the old rubric can lose to the initial plan.
        arms = {}
        for prior in cp["rounds"]:
            arms.update(prior["candidates"])
        arms.update(cp["candidates"])
        arms[digest(cp["pipeline"])] = {"pipeline": cp["pipeline"], "runs": cp["runs"]}
        initial_key = digest(cp["initial"])
        arms[initial_key] = {"pipeline": cp["initial"], "runs": cp["initial_dev"]}
        scored = await rescore_outputs(call, cp["proposed_spec"], dev, arms)
        working_runs = scored[digest(cp["pipeline"])]["runs"]
        base = scored.pop(initial_key)
        results = {k: {**arm, "comparison": compare_outputs(base["runs"], arm["runs"])} for k, arm in scored.items()}
        # Do not mix old and new judgments if a blind rescoring call failed.
        missing = {k: {case_id: run["error"] for case_id, run in arm["runs"].items() if "error" in run and "output" in run}
                   for k, arm in {initial_key: base, **scored}.items()}
        missing = {k: v for k, v in missing.items() if v}
        if missing:
            cp = save_rejections(cp, {k: arm["runs"] for k, arm in {initial_key: base, **scored}.items()})
        if missing and call.remaining > 0:
            raise ValueError(f"rubric rescoring incomplete: {missing}")
        ungraded = [{"pipeline": arm_id, "case_id": key, "questions": run["grade"].get("rubric_gaps", []), "evidence_gaps": run["grade"].get("evidence_gaps", [])}
                    for arm_id, arm in {initial_key: base, **scored}.items()
                    for key, run in arm["runs"].items() if "grade" in run and run["grade"]["score"] is None]
        report = {**cp["rubric_audit"], "rescore_errors": missing, "ungraded": ungraded}
        if missing or ungraded:
            evidence_only = bool(ungraded) and all(r["evidence_gaps"] and not r["questions"] for r in ungraded)
            report["status"] = ("budget_exhausted" if missing and not call.remaining else "error" if missing
                                else "evidence_unavailable" if evidence_only else "unresolved")
            report["proposed_version"] = report["version_after"]
            report["version_after"] = report["version_before"]
            report["reason"] = "보완 기준으로 재채점을 완료하지 못해 적용을 보류했습니다."
            return commit(cp, "verify_evaluator", rubric_audit=report)
        provisional = {k: v["comparison"] for k, v in cp["candidates"].items()}
        return commit(cp, "verify_evaluator", spec=cp["proposed_spec"], rubric_audit=report,
                      provisional=provisional, candidates=results, initial_dev=base["runs"], runs=working_runs)

    async def verify_evaluator(state):
        cp = state["checkpoint"]
        audit_status = cp["rubric_audit"]["status"]
        checks, issues = {}, []
        candidates = dict(cp["candidates"])
        cases = cp["cases"]
        if audit_status not in {"unresolved", "evidence_unavailable", "error", "budget_exhausted"}:
            revised = audit_status == "revised"
            base = cp["initial_dev"] if revised else cp["runs"]
            if revised:
                exploration_arm = cp["candidates"].get(digest(cp["pipeline"]), {"runs": base})
                cases = []
                for case, row in zip(dev, cp["cases"]):
                    if row.get("evaluator_audit"):
                        evidence = await evaluator_audit(call, cp["spec"], case, exploration_arm["runs"][case["id"]])
                        row = {**row, "revised_evaluator_audit": evidence}
                    cases.append(row)
            for row in cases:
                evidence = row.get("revised_evaluator_audit", row.get("evaluator_audit", {}))
                if evidence.get("status") in {"unstable", "error"}:
                    issues.append(f"{row['case_id']}: {evidence['status']} / {evidence['reason']}")
            if not issues:
                for key, arm in candidates.items():
                    if arm["comparison"]["eligible"]:
                        reserve = max(request_reserve.get(), final_cost(cp, arm["pipeline"]))
                        pairs = 2 * len(dev) * int(cp["spec"]["metric"] == "semantic")
                        if call.total_remaining < reserve + pairs:
                            candidates[key] = {**arm, "comparison": {**arm["comparison"], "eligible": False,
                                                                     "withheld": UNVERIFIED_FOR_BUDGET}}
                            continue
                        token = request_reserve.set(reserve)
                        try:
                            checks[key] = await pair_checks(call, cp["spec"], dev, base, arm["runs"])
                        finally:
                            request_reserve.reset(token)
        return commit(cp, "select", cases=cases, candidates=candidates, evaluator_checks=checks, evaluator_issues=issues)

    async def select(state):
        cp = state["checkpoint"]
        report = cp["rubric_audit"]
        revised = report["status"] == "revised"
        base = {"pipeline": cp["initial"], "runs": cp["initial_dev"]} if revised else cp
        results = cp["candidates"]
        if cp.get("regression_checks", {}).get("checks"):
            rules = cp["regression_checks"]["checks"]
            results = {key: {**arm, "comparison": {**arm["comparison"],
                            "regression_check_failures": regression_failures(rules, dev, arm["runs"])}}
                       for key, arm in results.items()}
        budget_stopped = report["status"] == "budget_exhausted"
        unresolved = report["status"] in {"unresolved", "evidence_unavailable", "error"}
        ungraded = [{"case_id": key, "questions": run["grade"].get("rubric_gaps", []),
                     "evidence_gaps": run["grade"].get("evidence_gaps", [])}
                    for arm in [base, *results.values()] for key, run in arm["runs"].items()
                    if run.get("grade", {}).get("score", 0) is None]
        if ungraded and not unresolved:
            evidence_only = all(row["evidence_gaps"] and not row["questions"] for row in ungraded)
            report = {**report, "status": "evidence_unavailable" if evidence_only else "unresolved",
                      "reason": "R9 could not score a development output.", "ungraded": ungraded}
            unresolved = True
        provisional = cp.get("provisional", {})
        judge_issues = list(cp.get("evaluator_issues", []))
        pair_issues = {}
        for candidate, checks in cp.get("evaluator_checks", {}).items():
            reasons = [f"{key}: {check['status']} / {check['reason']}" for key, check in checks.items()
                       if check["status"] != "stable"]
            if reasons:
                pair_issues[candidate] = " | ".join(reasons)
        global_hold = report["reason"] if unresolved or budget_stopped else " | ".join(judge_issues)
        if global_hold or pair_issues:
            if not provisional:
                provisional = {k: arm["comparison"] for k, arm in results.items()}
            results = dict(results)
            for key, arm in results.items():
                reason = global_hold or pair_issues.get(key)
                if reason:
                    results[key] = {**arm, "comparison": {**arm["comparison"], "eligible": False,
                                                         "withheld": reason}}
        if structure_locked(cp["spec"]):
            locked = pipeline_structure(cp["initial"])
            results = {key: arm if pipeline_structure(arm["pipeline"]) == locked else
                       {**arm, "comparison": {**arm["comparison"], "eligible": False,
                                              "withheld": "The pipeline structure is locked."}}
                       for key, arm in results.items()}
        eligible = [key for key, r in results.items()
                    if r["comparison"]["eligible"] and call.remaining >= final_cost(cp, r["pipeline"])]
        if pair_issues and not eligible:
            judge_issues.extend(f"{key[:12]}/{reason}" for key, reason in pair_issues.items())
        # A candidate the remaining requests could not verify ends the exploration for budget, not for no improvement.
        unverified = not eligible and any(arm["comparison"].get("withheld") == UNVERIFIED_FOR_BUDGET
                                          for arm in results.values())
        withheld = unresolved or budget_stopped or bool(judge_issues)
        policy_record = None
        if joint:
            selected = max(eligible, key=lambda k: joint_rank(k, results[k]["comparison"]), default=None)
        else:
            selected = max(eligible, key=lambda k: selection_rank(k, results[k]["comparison"]), default=None)
            if policies and len(eligible) > 1:
                policy_record = {"offered": policy_rows(eligible, results)}
                try:
                    selected = await policy_choice(policies["selection"], policy_record["offered"])
                except CodeStepError as error:
                    # The built-in order stands, and the failure counts against this selection code.
                    policy_record["error"] = str(error)
                policy_record["chosen"] = selected
        chosen = cp if withheld else results.get(selected, base)
        number = len(cp["rounds"]) + 1
        rounds = [*cp["rounds"], {"round": number, "cases": cp["cases"], "case_requests": cp.get("case_requests", {}),
                                  "composition": cp.get("composition"),
                                  "redesign": cp.get("redesign"), "few_shot": cp.get("few_shot"),
                                  "step_rewards": cp.get("step_reward_report"),
                                  "baseline": digest(base["pipeline"]),
                                  "exploration_baseline": digest(cp["pipeline"]), "candidates": results,
                                  "evaluator_checks": cp.get("evaluator_checks", {}), "evaluator_issues": judge_issues,
                                  "selected": None if withheld else digest(chosen["pipeline"]),
                                  "rubric_audit": report, "rubric_version": cp["spec"].get("rubric_version", 1),
                                  "provisional_comparisons": provisional}]
        if policy_record:
            rounds[-1]["selection_policy"] = policy_record
        if cp.get("memory_withheld"):
            rounds[-1]["memory_withheld"] = cp["memory_withheld"]
        if joint:
            winner = results[selected]["comparison"] if selected is not None and not withheld else {}
            rounds[-1]["joint_search"] = {**cp.get("joint_round", {}), "selected": rounds[-1]["selected"],
                                          "selection_basis": winner.get("selection_basis", "hold" if withheld else "incumbent"),
                                          "inference_cost_usd": winner.get("inference_cost_usd")}
        before, after = axis_scores(cp["spec"], cp["runs"]), axis_scores(cp["spec"], chosen["runs"])
        rounds[-1].update(axis_scores=after, focus_axis=round_focus(cp), axis_regressions=axis_regressions(before, after))
        held_scopes = scoped_hold(report, dev) if unresolved else []
        held_ids = {c["id"] for c in dev if c.get("scope") in held_scopes}
        if any(row["case_id"] not in held_ids for row in ungraded):
            held_scopes = []
        rounds[-1]["held_scopes"] = held_scopes
        probe = cp["spec"].get("frozen_diagnostic")
        pending = []
        if probe and not judge_issues and independent_frozen_diagnostic(report, ungraded):
            inspected = {(old["case_id"], old.get("diagnostic_output_digest"))
                         for rd in rounds for old in rd["cases"] if "frozen_diagnostic" in old}
            for row in cp["cases"]:
                key = row["case_id"]
                fingerprint = row.get("diagnostic_output_digest")
                if ((not held_scopes or key in held_ids)
                        and fingerprint == digest(cp["runs"][key].get("output")) and (key, fingerprint) not in inspected
                        and "diagnostic_decision" not in row
                        and any(item.get("step") == probe["repair_step"] and item.get("validity", {}).get("status") == "confirmed"
                                for item in row["items"])):
                    pending.append(key)
        # The round improved the pipeline only if the selected candidate is better in quality than the pipeline
        # the round started from: a higher score, or at equal score a readier case, a resolved violation or more
        # criteria met. Fewer calls alone is progress in cost, not in quality. After a rubric revision every
        # comparison is against the initial pipeline and the incumbent is itself a candidate, so measure against
        # the rescored incumbent.
        signals = []
        if not withheld and selected is not None and chosen["pipeline"] != cp["pipeline"]:
            signals = results[selected]["comparison"].get("improvements", [])
            if revised:
                shared = {key: run for key, run in cp["runs"].items() if key in chosen["runs"]}
                signals = comparison(shared, chosen["runs"])["improvements"] if shared else []
        rounds[-1]["improved"] = bool(set(QUALITY_SIGNALS) & set(signals))
        streak = next((count for count, rd in enumerate(reversed(rounds)) if rd.get("improved")), len(rounds))
        # Rounds that keep failing to improve it are a question for a person, not a reason to keep spending.
        perfect = bool(chosen["runs"]) and all(is_ready(run) and run_score(run) == 1 for run in chosen["runs"].values())
        stalled = (not withheld and not unverified and streak >= patience and not perfect
                   and (weighted or any(not is_ready(run) for run in chosen["runs"].values())))
        # With an exact metric, once every development case matches its reference another round can only
        # re-diagnose solved cases. A semantic rubric can still be amended by a later audit, and a cost search
        # may still look for a cheaper setting, so both keep their own stopping rules.
        solved = not withheld and not joint and (weighted or cp["spec"]["metric"] == "exact") and perfect
        rounds[-1]["solved"] = solved
        stop = ((withheld and not held_scopes) or number >= max_rounds or stalled or solved or
                (not revised and not unresolved and all(r["route"] == "keep" and not r.get("incomplete") for r in cp["cases"])
                 and not (joint and (selected is not None or cp.get("joint_round", {}).get("more_variants")))))
        clean = {k: v for k, v in cp.items() if k not in {"joint_round", "candidates", "composition", "redesign", "few_shot", "step_reward_report", "step_search", "rubric_audit", "proposed_spec", "provisional", "evaluator_checks", "evaluator_issues", "memory_withheld", "case_requests"}}
        # Phases restart the count; what outlives a phase is numbered over the whole run.
        shown = number + round_offset(cp)
        # Candidates that win a case but cannot be selected stay available to the next redesign.
        frontier = cp.get("frontier", []) if withheld else update_frontier(
            cp.get("frontier"), chosen["runs"], results, selected=rounds[-1]["selected"], round_number=shown,
            rubric_version=cp["spec"].get("rubric_version", 1))
        rounds[-1]["frontier"] = [{k: row[k] for k in ("id", "round", "wins", "losses")} for row in frontier]
        # What this round tried and measured becomes a prior for later runs and other projects.
        remember(store, run_id, manifest, {**rounds[-1], "round": shown}, cp["spec"]["metric"], cp["pipeline"])
        if stalled:
            clean["human_attention"] = {
                "kind": "no_improvement", "rounds_without_improvement": streak, "patience": patience, "round": shown,
                "reason": f"지표({cp['spec']['metric']} 점수)가 {streak}회차 연속 개선되지 않아 {shown}회차에서 멈췄습니다. "
                          "사람의 확인이 필요합니다."}
        phase = "finalize" if stop else "swarm"
        if budget_stopped or unverified or (not stop and not fits_round({**cp, "pipeline": chosen["pipeline"],
                                                           "runs": chosen["runs"], "rounds": rounds,
                                                           "held_scopes": held_scopes})):
            phase = "finalize"
            clean["stop_reason"] = "insufficient_exploration_budget"
        if budget_stopped:
            clean["incomplete_rubric_audit"] = report["reason"]
        if pending and not stalled and number < max_rounds and call.remaining >= final_cost(cp) + 1 + diagnostic_min_calls(probe):
            phase = "held_diagnostics"
            clean.update(diagnostic_source_round=number, pending_held_diagnostics=pending)
        return commit(clean, phase, pipeline=chosen["pipeline"], runs=chosen["runs"],
                      rounds=rounds, cases=[], held_scopes=held_scopes, frontier=frontier,
                      evidence_blocked=report["status"] == "evidence_unavailable",
                      rubric_blocked=unresolved and report["status"] != "evidence_unavailable",
                      evaluator_issues=judge_issues)

    async def held_diagnostics(state):
        cp = state["checkpoint"]
        source = cp["rounds"][cp["diagnostic_source_round"] - 1]
        previous = {r["case_id"]: r for r in source["cases"]}
        pending = list(cp["pending_held_diagnostics"])
        selected = pending[:manifest.get("case_slots_per_round", len(dev))]
        required_calls = 1 + diagnostic_min_calls(cp["spec"]["frozen_diagnostic"])
        if call.remaining < required_calls:
            return commit(cp, "swarm" if cp.get("held_scopes") and fits_round(cp) else "finalize")
        cases = []
        for case in dev:
            key = case["id"]
            row = {"case_id": key, "route": "scope_hold", "reason": source["rubric_audit"]["reason"],
                   "candidate": None, "items": [], "repair_attempted": False}
            if key in selected and call.remaining >= required_calls:
                pending.remove(key)
                try:
                    result = await diagnose_frozen_hold(call, cp["spec"], case, cp["pipeline"],
                                                        cp["runs"][key], previous[key])
                    row = {**result, "candidate": None, "repair_attempted": False,
                           "diagnostic_output_digest": previous[key]["diagnostic_output_digest"]}
                except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
                    row.update(route="error", incomplete=True, reason=f"Frozen diagnostic incomplete: {error}")
            cases.append(row)
        number = len(cp["rounds"]) + 1
        rd = {"round": number, "baseline": source["baseline"], "exploration_baseline": source["exploration_baseline"],
              "rubric_audit": source["rubric_audit"], "rubric_version": source["rubric_version"],
              "diagnostic_source_round": source["round"], "held_scopes": cp.get("held_scopes", []), "cases": cases, "candidates": {}, "selected": None}
        next_phase = "finalize"
        if number < max_rounds:
            if pending and call.remaining >= required_calls:
                next_phase = "held_diagnostics"
            elif cp.get("held_scopes") and fits_round({**cp, "rounds": [*cp["rounds"], rd]}):
                next_phase = "swarm"
        return commit(cp, next_phase, rounds=[*cp["rounds"], rd],
                      pending_held_diagnostics=pending)

    async def finalize(state):
        cp = state["checkpoint"]
        if cp.get("rubric_blocked") or cp.get("evidence_blocked") or cp.get("evaluator_issues"):
            if cp.get("rubric_blocked") or cp.get("evidence_blocked"):
                status = "evidence_unavailable" if cp.get("evidence_blocked") else "rubric_unresolved"
                report = cp["rounds"][-1]["rubric_audit"]
                reasons = [report["reason"], *(issue["question"] for issue in report.get("unresolved", []))]
                for row in report.get("ungraded", []):
                    reasons.extend(row["case_id"] + ": " + q for q in row.get("evidence_gaps", []))
            else:
                status, reasons = "evaluator_unverified", cp["evaluator_issues"]
            complete = {**cp, "phase": "review", "release_blocked": True,
                        "final": {"status": status, "comparison": None, "release_reasons": reasons}}
            return commit(complete, "freeze_pool")
        initial = await evaluate(call, cp["spec"], cp["initial"], manifest["final"])
        final = initial if cp["initial"] == cp["pipeline"] else await evaluate(
            call, cp["spec"], cp["pipeline"], manifest["final"])
        review = compare_outputs(initial, final)
        missing = {key: row["error"] for key, row in review["pairs"].items() if "error" in row}
        if missing and call.remaining > 0:
            save_rejections(cp, {"baseline": initial} if final is initial else {"baseline": initial, "working": final})
            raise ValueError(f"final evaluation incomplete: {missing}")
        # Final cases may expose a limitation, but never define a criterion in this run.
        if cp.get("regression_checks", {}).get("checks"):
            rules = cp["regression_checks"]["checks"]
            review["regression_check_failures"] = regression_failures(rules, manifest["final"], final)
        final_gap = any(row.get("rubric_gaps") for row in review["pairs"].values())
        evidence_gap = any(row.get("evidence_gaps") for row in review["pairs"].values())
        reasons = quality_failures("dev", cp["runs"]) + quality_failures("final", final)
        if evidence_gap:
            reasons.append("최종 출력의 일부 기준을 판정할 증거가 부족합니다.")
        if joint and cp["initial"] != cp["pipeline"]:
            # Development selects; the final split can veto but never choose an alternative.
            dev_comparison = compare_outputs(cp["initial_dev"], cp["runs"])
            if (dev_comparison["selection_basis"] == "lower_measured_cost" and review["mean_gain"] == 0
                    and review["selection_basis"] != "lower_measured_cost"):
                reasons.append("Final evaluation did not confirm the development inference cost saving.")
        if final_gap:
            reasons.append("최종 확인 사례에 현재 명세로 채점할 수 없는 출력이 있습니다.")
        reasons.extend(f"final/{key}: {message}" for key, message in missing.items())
        if missing:
            seen = seen_fanout(traced_runs(cp))
            reasons.extend(fanout_shortfalls(manifest, cp["initial"], initial, seen))
            if final is not initial:
                reasons.extend(fanout_shortfalls(manifest, cp["pipeline"], final, seen))
        for key, pair in review["pairs"].items():
            if pair.get("delta", 0) < 0 or pair.get("new_violations") or pair.get("readiness_regressed"):
                reasons.append(f"final/{key}: 기존 기준판 대비 회귀")
        checks = {}
        incomplete_audit = cp.get("incomplete_rubric_audit")
        if incomplete_audit:
            reasons.append(incomplete_audit)
        status = ("rubric_unresolved" if final_gap else "evidence_unavailable" if evidence_gap
                  else "budget_exhausted" if missing or incomplete_audit else "complete")
        if not reasons and cp["initial"] != cp["pipeline"]:
            checks = await pair_checks(call, cp["spec"], manifest["final"], initial, final)
            reasons.extend(f"final/{key}: {row['status']} / {row['reason']}"
                           for key, row in checks.items() if row["status"] != "stable")
            if reasons:
                status = "evaluator_unverified"
        exposure = store.final_exposure(run_id, manifest["final"])
        complete = {**cp, "phase": "review", "rubric_blocked": final_gap, "release_blocked": bool(reasons),
                    "final": {"baseline": initial, "working": final, "comparison": review,
                              **({"exposure": exposure} if exposure else {}),
                              "release_reasons": reasons, "evaluator_checks": checks,
                              "status": status}}
        return commit(complete, "freeze_pool")

    async def freeze_pool(state):
        cp = state["checkpoint"]
        pool = checkpoint_pool(dev, cp)
        controls = manifest.get("frozen_controls", [])
        # A single observed output offers no selector choice. Keep it in exports and
        # count it, but do not spend calibration calls unless it is a labeled control.
        comparable = [row for row in pool if len({digest(v) for v in row["outputs"].values()}) >= 2]
        # Labelled controls first: their grades are reserved and decide the release, the other rows are not.
        return commit(cp, "pool_select", frozen_pool=controls + comparable,
                      pool_coverage={"development_cases": len(pool), "with_alternatives": len(comparable),
                                     "controls": len(controls)})

    async def pool_select(state):
        cp = state["checkpoint"]
        synthetic = cp["spec"].get("research_features", {}).get("synthetic_controls")
        # Without labeled controls the comparison of the two evaluators can only be recorded, not acted on,
        # so its grading calls are spent only on request.
        compare = manifest.get("frozen_controls") or manifest.get("compare_evaluators") or synthetic
        locked = await select_frozen_pool(call, cp["spec"], cp["frozen_pool"]) if cp["frozen_pool"] and compare else None
        phase = "generate_controls" if synthetic else "pool_audit"
        return commit(cp, phase, locked_selectors=locked)

    async def generate_controls(state):
        cp = state["checkpoint"]
        # Answer-pair synthesis happens after the real selectors are locked. It cannot change selection.
        controls = await generate_control_pairs(call, cp["spec"], dev, cp["runs"])
        return commit(cp, "score_controls", synthetic_controls=controls)

    async def score_controls(state):
        cp = state["checkpoint"]
        controls = cp["synthetic_controls"]
        if controls["pool"]:
            locked = await select_frozen_pool(call, cp["spec"], controls["pool"])
            controls = {**controls, "locked": locked, "audit": audit_frozen_pool(controls["pool"], locked)}
        return commit(cp, "pool_audit", synthetic_controls=controls)

    async def pool_audit(state):
        cp = state["checkpoint"]
        audit_result = audit_frozen_pool(cp["frozen_pool"], cp["locked_selectors"]) if cp["locked_selectors"] else None
        reasons = list(cp["final"].get("release_reasons", []))
        for control in manifest.get("frozen_controls", []):
            key = control["id"]
            panel = cp["locked_selectors"]["selectors"]["current"][key]
            checks = audit_result["cases"][key]["current"]["checks"]
            short = sorted(arm for arm, grade in panel["grades"].items() if grade.get("budget_exhausted"))
            if short:
                reasons.append(f"control/{key}: 요청 예산이 부족해 {', '.join(short)} 출력의 판정을 독립 라벨로 확인하지 못했습니다.")
                continue
            if any(check["status"] != "pass" for check in checks):
                reasons.append(f"control/{key}: 평가기가 사전 지정한 행동 검사를 통과하지 못했습니다.")
            for arm, label in control.get("labels", {}).items():
                if label == "unknown":
                    continue
                grade = panel["grades"][arm]
                if ("error" in grade or grade.get("score") is None or
                        (readiness(grade) == "ready") != (label == "acceptable")):
                    reasons.append(f"control/{key}/{arm}: 현재 평가기의 판정을 독립 라벨로 확인하지 못했습니다.")
        complete = {**cp, "phase": "review", "selector_audit": audit_result,
                    "release_blocked": bool(reasons) or cp.get("release_blocked", False),
                    "final": {**cp["final"], "release_reasons": reasons}}
        store.pending(run_id, complete)
        return {"checkpoint": complete}

    async def approval(state):
        """Wait for the reviewer. Nothing is released until a person answers this interrupt."""
        cp = state["checkpoint"]
        final = cp.get("final", {})
        question = {
            "run_id": run_id, "project": manifest["project"], "choices": ["approve", "hold", "reject"],
            "release_blocked": bool(cp.get("rubric_blocked") or cp.get("release_blocked")),
            "release_reasons": final.get("release_reasons", []), "pipeline": cp["pipeline"],
            "human_attention": cp.get("human_attention"), "error": state.get("decision_error")}
        decision = interrupt(question)
        while not isinstance(decision, str):
            # Only an older version resumed with other JSON values. The thread replays that answer first on
            # every resume, so it is refused here and the next interrupt of this node takes the new answer.
            decision = interrupt({**question, "error": "Decision must be approve, hold or reject"})
        # The store validates the decision (a blocked run cannot be approved) and keeps the audit record.
        # A refused answer must not fail the node: the thread would replay that same answer on every
        # later resume. It is reported and the graph waits again.
        try:
            store.decide(run_id, decision)
        except ValueError as error:
            return {"decision": None, "decision_error": str(error)}
        return {"decision": decision, "decision_error": None}

    graph = StateGraph(GraphState)
    stages = {"specify": specify, "axis_review": axis_review, "baseline": baseline, "learn_checks": learn_checks, "swarm": swarm, "compare": compare,
              "compose": compose, "redesign": redesign, "few_shot": few_shot, "freeze_pool": freeze_pool, "pool_select": pool_select, "pool_audit": pool_audit,
              "generate_controls": generate_controls, "score_controls": score_controls,
              "audit_rubric": audit_rubric, "rescore": rescore, "verify_evaluator": verify_evaluator,
              "select": select, "held_diagnostics": held_diagnostics, "finalize": finalize}
    before_audit = {"compare", "compose", "redesign", "few_shot"}
    exploration = before_audit | {"audit_rubric", "rescore", "verify_evaluator", "held_diagnostics"}
    for name, fn in stages.items():
        graph.add_node(name, reserve_final(fn, preserve_audit=name in before_audit) if name in exploration else fn)
    graph.add_node("case", case)
    graph.add_node("collect", collect)
    final_stage = END if dev_only else "finalize"

    def next_stage(state):
        phase = state["checkpoint"].get("phase", "specify")
        # A run saved before step search was removed resumes at the stage that followed it.
        return "audit_rubric" if phase == "step_search" else final_stage if phase == "finalize" else phase
    graph.add_conditional_edges(START, next_stage, {**{k: k for k in stages}, END: END})
    graph.add_conditional_edges("specify", next_stage, {k: k for k in ("axis_review", "baseline")})
    graph.add_edge("axis_review", "baseline")
    graph.add_conditional_edges("baseline", next_stage, {k: k for k in ("learn_checks", "swarm")})
    graph.add_edge("learn_checks", "swarm")
    graph.add_conditional_edges("swarm", fan_out, ["case", "collect", final_stage])
    graph.add_edge("case", "collect")
    graph.add_edge("collect", "compare")
    graph.add_edge("compare", "compose")
    graph.add_edge("compose", "redesign")
    graph.add_edge("redesign", "few_shot")
    graph.add_edge("few_shot", "audit_rubric")
    graph.add_conditional_edges("audit_rubric", next_stage, {k: k for k in ("rescore", "verify_evaluator")})
    graph.add_edge("rescore", "verify_evaluator")
    graph.add_edge("verify_evaluator", "select")
    graph.add_conditional_edges("select", next_stage, {k: k for k in ("swarm", "held_diagnostics", final_stage)})
    # The node also returns to a new round when a held scope remains and the budget allows it.
    graph.add_conditional_edges("held_diagnostics", next_stage, {k: k for k in ("swarm", "held_diagnostics", final_stage)})
    graph.add_edge("finalize", "freeze_pool")
    graph.add_edge("freeze_pool", "pool_select")
    graph.add_conditional_edges("pool_select", next_stage, {k: k for k in ("generate_controls", "pool_audit")})
    graph.add_edge("generate_controls", "score_controls")
    graph.add_edge("score_controls", "pool_audit")
    if checkpointer is None:
        graph.add_edge("pool_audit", END)
    else:
        graph.add_node("approval", approval)
        graph.add_edge("pool_audit", "approval")
        # A hold or a refused answer keeps the run open: the graph waits again for the final decision.
        graph.add_conditional_edges("approval", lambda state: END if state.get("decision") in ("approve", "reject")
                                    else "approval", ["approval", END])
    return graph.compile(checkpointer=checkpointer).with_config(recursion_limit=max(100, 40 + 16 * max_rounds))
