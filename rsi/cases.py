"""Case-local optimizer roles. Each call starts with a fresh, explicit input."""

import asyncio
import hashlib
import json
import re
from collections import deque
from copy import deepcopy
from pathlib import Path

from .contrast import DIRECTION, directions
from .diagnostics import check_intervention, diagnostic_for, diagnostic_min_calls, diagnostic_rules, rejection_evidence, run_frozen_diagnostic
from .memory import reused_proposal, select_lessons
from .redesign import restructure_request
from .replanning import alternative_route, check_replanned_patch, repair_step_id
from .model import BudgetExceeded
from .pipeline import OPS, PipelineExecutionError, pipeline_structure, structure_locked, validate_pipeline
from .sandbox import CodeStepError, run_policy, verify_new_code
from .preservation import merge_preservation, path_identities, path_identity
from .regression_checks import regression_failures
from .reliability import grade_error, grade_output, grading_evidence, readiness, repeat_status, same_output, semantic_spec

NEEDS = {
    "select_input", "preserve_content", "format", "transform", "interpret",
    "missing_fact", "wiring", "evaluate", "unknown",
}


def strings(value, field):
    if not isinstance(value, list) or not all(isinstance(s, str) and s.strip() for s in value):
        raise ValueError(f"{field} must be a list of nonempty strings")
    return value


def required_text(data, key):
    if not isinstance(data, dict) or not isinstance(data.get(key), str) or not data[key].strip():
        raise ValueError(f"Missing or invalid {key}")
    return data[key]


async def verdict(call, role, payload, allowed, evidence=None):
    try:
        data = await call(role, payload)
        # Surrounding spaces are no different answer, as with the IDs of other roles.
        status = required_text(data, "status").strip()
        if status not in allowed:
            raise ValueError(f"Invalid {role} status")
        # The evidence reader compares this status with what the reply says elsewhere, so it gets the trimmed one.
        return {"status": status, "reason": required_text(data, "reason"),
                **(evidence({**data, "status": status}) if evidence else {})}
    except Exception as error:
        return {"status": "unknown", "reason": f"{role} unavailable: {error}", "incomplete": True}


def runtime_issue(issue, pipeline, runtime_values):
    # Only deployment-visible literals and vocabulary cross into the feasibility call.
    valid_steps = {"input"} | {step["id"] for step in pipeline["steps"]}
    target = issue.get("step")
    need = issue.get("need")
    excerpt = issue.get("runtime_excerpt")
    return {
        "step": target if isinstance(target, str) and target in valid_steps else None,
        "need": need if isinstance(need, str) and need in NEEDS else "unknown",
        "runtime_excerpt": excerpt if isinstance(excerpt, str) and excerpt in runtime_values else "",
    }


def execution_evidence(run):
    """Use observed values and execution errors, excluding evaluator metadata."""
    trace = [{k: row[k] for k in ("id", "op", "inputs", "output", "error") if k in row}
             for row in run["trace"]]
    return {"output": run["output"], "trace": trace}


def verification_spec(spec):
    clean = semantic_spec(spec)
    return {k: clean[k] for k in ("guide", "requirements", "preferences", "scoring_sheet", "metric", "rubric_additions")
            if k in clean}


def verification_case(case):
    result = {k: case[k] for k in ("input", "scope") if k in case}
    expected = case.get("expected")
    if isinstance(expected, dict) and "human_reviews" in expected:
        expected = {k: value for k, value in expected.items() if k != "human_reviews"}
    if expected is not None and expected != {}:
        result["expected"] = expected
    return result


def blind_allegation(item, case, run):
    claim = item["claim"]
    grade = run.get("grade", {})
    commentary = [case.get("review"), grade.get("reason")]
    commentary.extend(row.get("observation") for row in grade.get("assessments", [])
                      if isinstance(row, dict))
    if any(isinstance(text, str) and text.strip() and text.casefold() in claim.casefold()
           for text in commentary):
        return {}
    if re.search(r"\b(?:score|grade)\s*(?::|=|of|is)?\s*\d|\b(?:grader|evaluator|judge)\b",
                 claim, re.IGNORECASE):
        return {}
    return {k: item[k] for k in ("claim", "required_fact") if k in item}


async def extract_required_facts(call, guide):
    if not guide.strip():
        return []
    response = await call("R3", {"mode": "required_facts", "guide": guide})
    return parse_required_facts(response, guide, prefix="F")


async def extract_case_facts(call, guide, case, reference_input_path):
    reference = grounding_reference({"reference_input_path": reference_input_path}, case)
    if not guide.strip() or reference is None:
        return []
    response = await call("R3", {"mode": "case_facts", "guide": guide, "source": reference})
    return parse_required_facts(response, guide, prefix="C", source=reference)


def parse_required_facts(response, guide, *, prefix, source=None):
    rows = response.get("facts")
    if not isinstance(rows, list):
        raise ValueError("R3 did not return required facts")
    facts = []
    seen = set()
    for row in rows:
        fact = required_text(row, "text")
        quote = required_text(row, "guide_quote")
        if quote not in guide:
            raise ValueError("Required fact does not cite an exact guide excerpt")
        provenance = {}
        if source is not None:
            provenance["source_location"] = evidence_at(source, row.get("source_location"), (["source"],))
        key = " ".join(fact.casefold().split())
        if key not in seen:
            facts.append({"id": f"{prefix}{len(facts) + 1}", "text": fact, "guide_quote": quote, **provenance})
            seen.add(key)
    return facts


_OUTPUT_ROOTS = (["actual", "output"], ["output"])
_REFERENCE_ROOTS = (["reference_grounding", "reference"], ["reference"])


def evidence_at(value, location, wrappers=()):
    if not isinstance(location, dict) or set(location) != {"path", "excerpt"}:
        raise ValueError("Evidence needs a path and literal excerpt")
    excerpt = required_text(location, "excerpt")
    path = location["path"]
    try:
        selected = protected_value(value, {"path": path})
    except ValueError:
        # Accept a request-relative path only if it names this specific evidence channel.
        prefix = next((w for w in wrappers if isinstance(path, list) and path[:len(w)] == w), None)
        if prefix is None:
            raise
        path = path[len(prefix):]
        selected = protected_value(value, {"path": path})
    if isinstance(selected, str):
        literals = [selected]
    else:
        # A model may quote a JSON value with or without spaces after separators; both are the same text.
        literals = [json.dumps(selected, ensure_ascii=False),
                    json.dumps(selected, ensure_ascii=False, separators=(",", ":"))]
    if not any(excerpt in literal for literal in literals):
        raise ValueError("Evidence excerpt is absent from its cited location")
    return {"path": path, "excerpt": excerpt}


def read_coverage(report, facts, output, gaps):
    lens = "required fact coverage"
    rows = report.get("coverage")
    if not isinstance(rows, list):
        gaps.append({"lens": lens, "reason": "Missing per-fact coverage"})
        rows = []
    keyed = {}
    seen = set()
    known = {fact["id"] for fact in facts}
    for row in rows:
        try:
            fact_id = required_text(row, "fact_id")
            if fact_id not in known or fact_id in seen:
                keyed.pop(fact_id, None)
                raise ValueError(f"Unknown or duplicate required fact ID {fact_id}")
            seen.add(fact_id)
            status = required_text(row, "status")
            if status not in {"covered", "missing", "uncertain", "not_applicable"}:
                raise ValueError(f"Unknown coverage status for {fact_id}")
            locations = row.get("locations")
            if not isinstance(locations, list) or (status == "covered" and not locations):
                raise ValueError(f"Covered fact {fact_id} requires output locations")
            keyed[fact_id] = {"fact_id": fact_id, "status": status,
                              "locations": [evidence_at(output, loc, _OUTPUT_ROOTS) for loc in locations],
                              "reason": required_text(row, "reason")}
        except (ValueError, TypeError) as error:
            gaps.append({"lens": lens, "reason": str(error)})
    for fact in facts:
        if fact["id"] not in keyed:
            gaps.append({"lens": lens, "reason": f"No usable coverage for {fact['id']}"})
    return [keyed[fact["id"]] for fact in facts if fact["id"] in keyed]


def diagnostic_facts(spec, case_facts):
    facts = {}
    for fact in [*spec.get("required_facts", []), *(case_facts or [])]:
        key = " ".join(fact["text"].casefold().split())
        facts.setdefault(key, fact)
    return list(facts.values())


async def recheck_fact_coverage(call, facts, case_input, before, baseline_output, probe, remaining):
    applicable = {row["fact_id"]: row["status"] for row in before if row["status"] in {"missing", "covered"}}
    frozen = [fact for fact in facts if fact["id"] in applicable]
    empty = {"rows": [], "transitions": []}
    if not frozen:
        return {**empty, "status": "skipped", "reason": "No validated applicable baseline facts"}
    if "output" not in probe or "execution_error" in probe:
        return {**empty, "status": "skipped", "reason": "No successful repair probe output"}
    if same_output(baseline_output, probe["output"]):
        return {**empty, "status": "skipped", "reason": "Repair probe output did not change"}
    if getattr(call, "remaining", remaining) <= 1:
        return {**empty, "status": "skipped", "reason": "Insufficient request budget for optional coverage recheck"}
    gaps = []
    try:
        response = await call("R3", {"mode": "details", "lens": "required fact coverage",
                                     "required_facts": frozen, "case": {"input": case_input},
                                     "actual": {"output": probe["output"]}})
        rows = read_coverage(response, frozen, probe["output"], gaps)
    except Exception as error:  # noqa: BLE001 - optional coverage evidence must not affect promotion.
        return {**empty, "status": "unavailable", "reason": str(error)}
    transitions = []
    for row in rows:
        fact_id = row["fact_id"]
        old, new = applicable[fact_id], row["status"]
        status = {("missing", "covered"): "restored", ("covered", "missing"): "lost",
                  ("missing", "missing"): "unchanged", ("covered", "covered"): "unchanged"}.get(
                      (old, new), "unresolved")
        transitions.append({"fact_id": fact_id, "before": old, "after": new, "status": status})
    return {"status": ("partial" if rows else "unavailable") if gaps else "checked",
            "rows": rows, "transitions": transitions, "gaps": gaps}


async def diagnose(call, spec, case, base, baseline_run, history, *,
                   coverage=None, case_facts=None, regression_checks=()):
    view = {"spec": spec, "case": case, "actual": baseline_run, "pipeline": base, "history": history}
    features = spec.get("research_features", {})
    items, gaps = [], []
    try:
        overview = await call("R3", {"mode": "overview", **view})
        lenses = list(dict.fromkeys(strings(overview.get("lenses"), "lenses")))
    except Exception as error:
        if not features.get("finesure"):
            raise
        lenses = []
        gaps.append({"lens": "overview", "reason": str(error)})
    details = [(lens, {}) for lens in lenses]
    facts = []
    if features.get("finesure"):
        facts = diagnostic_facts(spec, case_facts)
        if spec.get("required_facts_error"):
            gaps.append({"lens": "required fact coverage", "reason": spec["required_facts_error"]})
    if facts and "execution_error" not in baseline_run:
        details.append(("required fact coverage", {"required_facts": facts}))
    # Learned assertions that failed on this output become one more symptom to localize and repair.
    failed = set(regression_failures(regression_checks, [case], {case["id"]: baseline_run}).get(case["id"], []))
    if failed:
        details.append(("regression check failures",
                        {"regression_check_failures": [rule for rule in regression_checks if rule["check_id"] in failed]}))
    reports = await asyncio.gather(*(call("R3", {"mode": "details", "lens": lens, **view, **extra})
                                     for lens, extra in details), return_exceptions=True)
    for (lens, extra), report in zip(details, reports):
        if isinstance(report, Exception):
            gaps.append({"lens": lens, "reason": str(report)})
            continue
        if "required_facts" in extra and isinstance(report, dict):
            checked = read_coverage(report, facts, baseline_run["output"], gaps)
            if coverage is not None:
                coverage.extend(checked)
            by_id = {fact["id"]: fact for fact in facts}
            for row in checked:
                if row["status"] != "missing":
                    continue
                fact = by_id[row["fact_id"]]
                items.append({
                    "id": f"i{len(items) + 1}", "lens": lens, "repair_attempted": False,
                    "claim": f"The output omits the required fact: {fact['text']}",
                    "evidence": row["reason"], "alternative": "The output may convey the fact indirectly.",
                    "need": "preserve_content", "step": base["steps"][-1]["id"], "runtime_excerpt": "",
                    "required_fact": fact,
                })
            continue
        if not isinstance(report, dict) or not isinstance(report.get("items"), list):
            gaps.append({"lens": lens, "reason": "Missing diagnostic checklist"})
            continue
        for raw in report["items"]:
            try:
                item = {k: required_text(raw, k) for k in ("claim", "evidence", "alternative")}
                # Optional hints: a value that is not text is kept as absent, like a missing or unknown one.
                item.update({k: v if isinstance(v := raw.get(k), str) else None
                             for k in ("need", "step", "runtime_excerpt")})
            except ValueError as error:
                gaps.append({"lens": lens, "reason": str(error)})
                continue
            item.update(id=f"i{len(items) + 1}", lens=lens, repair_attempted=False)
            items.append(item)
    return items, gaps


def atomic_claims(data, output, reference):
    rows = data.get("atomic_claims")
    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError("R4 needs at most eight atomic claims for the contested part")
    claims = []
    for row in rows:
        status = required_text(row, "status").strip()
        if status not in {"supported", "contradicted", "insufficient"}:
            raise ValueError("Unknown atomic claim status")
        locations = row.get("reference_locations")
        if not isinstance(locations, list) or (status != "insufficient" and not locations):
            raise ValueError("Supported or contradicted claims require reference evidence")
        claims.append({
            "claim": required_text(row, "claim"), "status": status,
            "output_location": evidence_at(output, row.get("output_location"), _OUTPUT_ROOTS),
            "reference_locations": [evidence_at(reference, loc, _REFERENCE_ROOTS) for loc in locations],
        })
    return {"atomic_claims": claims}


def operational_prerequisites(data):
    row = data.get("prerequisites")
    details = {key: required_text(row, key).strip() if key.endswith("_status") else required_text(row, key) for key in
               ("subgoal", "runtime_fact", "fact_status", "operation", "operation_status")}
    statuses = {details["fact_status"], details["operation_status"]}
    if not statuses <= {"available", "missing", "unknown", "not_needed"}:
        raise ValueError("Invalid runtime fact or operation status")
    status = "impossible" if "missing" in statuses else "unknown" if "unknown" in statuses else "possible"
    if data["status"] != status:
        raise ValueError("Feasibility verdict conflicts with its prerequisites")
    if details["operation_status"] == "available" and details["operation"] not in OPS:
        raise ValueError("Available operation is not declared")
    return {"prerequisites": details}


def grounding_reference(spec, case):
    if case.get("reference") is not None:
        return case["reference"]
    path = spec.get("reference_input_path")
    if path is None:
        return None
    try:
        return protected_value(case["input"], {"path": path})
    except ValueError:
        return None


async def verify_item(call, spec, case, base, baseline_run, item, visible_literals):
    features = spec.get("research_features", {})
    operational = {
        "guide": spec["guide"], "input": case["input"], "output": baseline_run["output"],
        "trace": baseline_run["trace"], "pipeline": base,
        "mode": "runtime_feasibility",
        "suspected_operation": runtime_issue(item, base, visible_literals),
    }
    validity = {"item": item.copy(), "spec": spec, "case": case, "actual": baseline_run}
    if features.get("blind_verifier"):
        validity = {
            "blind_verifier": True, "item": {**operational["suspected_operation"],
                                             **blind_allegation(item, case, baseline_run)},
            "spec": verification_spec(spec), "case": verification_case(case),
            "actual": execution_evidence(baseline_run),
        }
    reference = grounding_reference(spec, case) if features.get("refchecker") else None
    refcheck = features.get("refchecker") and reference is not None
    if refcheck:
        validity["reference_grounding"] = {"reference": reference}
    toolbh = features.get("toolbh")
    if toolbh:
        operational.update(inspect_prerequisites=True, allowed_operation_ids=sorted(OPS))
    valid, feasible = await asyncio.gather(
        verdict(call, "R4", validity, {"confirmed", "rejected", "unknown"},
                (lambda data: atomic_claims(data, baseline_run["output"], reference)) if refcheck else None),
        verdict(call, "R5", operational, {"possible", "impossible", "unknown"},
                operational_prerequisites if toolbh else None),
    )
    item["validity"], item["feasibility"] = valid, feasible
    if valid["status"] != "confirmed":
        item["reason"] = valid["reason"]
    elif feasible["status"] != "possible":
        item["reason"] = feasible["reason"]
    else:
        item["reason"] = "Eligible for experiment selection"
    item["status"] = "deferred"


def upstream_rows(base, baseline_run):
    """Trace rows of the observed ancestors of the final observed stage: only they can explain its value."""
    trace = execution_evidence(baseline_run)["trace"]
    if len(trace) < 2:
        return {}
    steps = {step["id"]: step for step in base["steps"]}
    upstream = set()
    sources = list(steps[trace[-1]["id"]]["sources"])
    while sources:
        source = sources.pop()
        if source in steps and source not in upstream:
            upstream.add(source)
            sources.extend(steps[source]["sources"])
    return {row["id"]: row for row in trace[:-1] if row["id"] in upstream}


async def upstream_feedback(call, base, baseline_run, items, remaining):
    """Get one independent diagnostic response for observed upstream components."""
    eligible = upstream_rows(base, baseline_run) if items else {}
    if not eligible:
        return []
    trace = execution_evidence(baseline_run)["trace"]
    steps = {step["id"]: step for step in base["steps"]}
    if getattr(call, "remaining", remaining) <= 1:
        raise BudgetExceeded("Upstream diagnosis skipped to reserve the request for R6")
    symptoms = {item["id"]: item for item in items}
    response = await call("R3", {
        "mode": "backward", "actual_output": baseline_run["output"], "trace": trace,
        "upstream_steps": [steps[step] for step in eligible],
        "symptoms": [{k: item[k] for k in ("id", "claim", "step", "validity")} for item in items],
    })
    rows = response.get("feedback")
    if not isinstance(rows, list) or len(rows) > len(items):
        raise ValueError("R3 backward diagnosis needs at most one response per symptom")
    feedback = {}
    for row in rows:
        item_id = required_text(row, "item_id")
        step = required_text(row, "step")
        if item_id not in symptoms or item_id in feedback or step not in eligible:
            raise ValueError("Backward diagnosis used an unknown symptom or ineligible step")
        feedback[item_id] = {
            "item_id": item_id, "step": step, "evidence": evidence_at(eligible[step], row.get("evidence")),
            "direction": required_text(row, "direction"), "alternative": required_text(row, "alternative"),
        }
    return list(feedback.values())


class PatchPreconditionError(ValueError):
    def __init__(self, message, edit_offset, index, expected, actual):
        super().__init__(message)
        self.details = {"edit_offset": edit_offset, "step_index": index,
                        "expected_before": expected, "actual_before": actual}


def previous_patch_writer(applied, current_edits, failure):
    """Identify a committed writer only for a value conflict on the same named step."""
    expected, actual = failure["expected_before"], failure["actual_before"]
    if (not isinstance(expected, dict) or not isinstance(actual, dict)
            or not isinstance(actual.get("id"), str) or expected.get("id") != actual["id"]):
        return None
    # Edits before the failing edit may have changed this step inside the rejected proposal.
    for item_id, edits in reversed([*applied, (None, current_edits[:failure["edit_offset"]])]):
        for offset in reversed(range(len(edits))):
            edit = edits[offset]
            if edit["before"] == edit["after"]:
                continue
            if any(isinstance(value, dict) and value.get("id") == actual["id"]
                   for value in (edit["before"], edit["after"])):
                if item_id is not None and edit["after"] == actual:
                    return {"item_id": item_id, "edit_offset": offset}
                return None
    return None


def splice_pipeline(pipeline, edits):
    """Apply one item's edits atomically, validating value and index preconditions."""
    if not isinstance(edits, list):
        raise ValueError("edits must be a list")
    steps = deepcopy(pipeline["steps"])
    for offset, edit in enumerate(edits):
        if not isinstance(edit, dict) or not {"index", "before", "after"} <= edit.keys():
            raise ValueError("An edit requires index, before and after")
        index, before, after = edit["index"], edit["before"], edit["after"]
        if type(index) is not int or not 0 <= index <= len(steps):
            raise PatchPreconditionError("Step index is out of bounds", offset, index, before, None)
        if after is not None and not isinstance(after, dict):
            raise ValueError("Replacement must be a step object")
        if index == len(steps) and before is None and after is not None:
            steps.append(after)
        elif index == len(steps) or before != steps[index]:
            raise PatchPreconditionError("Step precondition no longer matches", offset, index, before,
                                         steps[index] if index < len(steps) else None)
        elif after is None:
            steps.pop(index)
        else:
            steps[index] = after
    updated = {"steps": steps}
    validate_pipeline(updated)
    if updated == pipeline:
        raise ValueError("No change to the pipeline")
    return updated


def selected_items(route, items):
    ids = strings(route.get("ids"), "ids")
    known = {item["id"]: item for item in items}
    if len(set(ids)) != len(ids) or any(i not in known for i in ids):
        raise ValueError("Router used duplicate or unknown item IDs")
    return [known[i] for i in ids]


def single_experiment(route, items):
    if not isinstance(route, dict) or route.get("route") not in {
        "change", "diagnostic", "observe", "evaluator", "rubric_gap", "defer", "keep", "restructure"
    }:
        raise ValueError("Unknown experiment route")
    for key in ("reason", "hypothesis", "falsifier"):
        required_text(route, key)
    selected = selected_items(route, items)
    if route["route"] == "change" and (not selected or any(
        row["validity"]["status"] != "confirmed" or row["feasibility"]["status"] != "possible"
        for row in selected
    )):
        raise ValueError("Change requires a confirmed and feasible item for every selected ID")
    if route["route"] == "rubric_gap":
        required_text(route, "rubric_question")
    if route["route"] == "restructure":
        if not selected or any(row["validity"]["status"] != "confirmed" for row in selected):
            raise ValueError("Restructure requires confirmed items")
        restructure_request(route)
    return selected


def read_audit(response, items):
    rows = response.get("items")
    if not isinstance(rows, list) or len(rows) != len(items):
        raise ValueError("R8 did not return one disposition for each checklist item")
    keyed = {}
    for row in rows:
        key, status = required_text(row, "id").strip(), required_text(row, "status").strip()
        if key in keyed or status not in {"reflected", "deferred", "regressed"}:
            raise ValueError("Invalid R8 item ID or status")
        keyed[key] = {"status": status, "reason": required_text(row, "reason")}
    if set(keyed) != {item["id"] for item in items}:
        raise ValueError("R8 checklist IDs do not match")
    return keyed, strings(response.get("side_effects"), "side_effects")


def protected_value(output, rule, *, trace=()):
    step, _ = path_identity(rule)
    path = rule["path"]
    value = output
    if step is not None:
        row = next((row for row in trace if row["id"] == step), None)
        if row is None or "error" in row or "output" not in row:
            raise ValueError(f"No observed output for protected step {step!r}")
        value = row["output"]
    for key in path:
        if isinstance(value, dict) and isinstance(key, str) and key in value or isinstance(value, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            location = f"step {step!r}" if step is not None else "final output"
            raise ValueError(f"Missing protected output path {path!r} in {location}")
    ignore = strings(rule.get("ignore_literals", []), "preserve.ignore_literals")
    if ignore:
        if not isinstance(value, str):
            raise ValueError("ignore_literals only applies to a text field")
        for token in sorted(set(ignore), key=lambda token: (-len(token), token)):
            value = value.replace(token, "")
    return value


def intervention_contract(route, selected, pipeline, case_id, baseline_run, *, release_paths=None):
    roles = route.get("component_roles", {})
    available = {step["id"] for step in pipeline["steps"]}
    if not isinstance(roles, dict) or any(key not in available or not isinstance(role, str) or not role.strip()
                                          for key, role in roles.items()):
        raise ValueError("component_roles must map existing step IDs to their distinct responsibilities")
    frozen_rules = []
    for frozen in merge_preservation(route.get("preserve", [])):
        if "step" in frozen and frozen["step"] not in available:
            raise ValueError(f"Unknown preservation step {frozen['step']!r}")
        frozen.setdefault("source", "unspecified")
        if len(selected) == 1:
            frozen["owner_item"] = selected[0]["id"]
        frozen["frozen_value"] = deepcopy(protected_value(baseline_run["output"], frozen,
                                                          trace=baseline_run["trace"]))
        if "until_item" in frozen:
            owner = required_text(frozen, "until_item")
            if (frozen["source"] in ("user_guide", "verified_repair") or not frozen["path"]
                    or path_identity(frozen) not in path_identities((release_paths or {}).get(owner, []))):
                # An unknown owner or an unreviewed path cannot relax preservation.
                frozen.pop("until_item")
            elif owner in {i["id"] for i in selected}:
                # The router may share a preserve list across items. This exact path belongs to this item.
                continue
        frozen_rules.append(frozen)
    for key in ("expected_behavior", "risk", "new_component_role"):
        if key in route:
            required_text(route, key)
    step_indices = {row["id"]: index for index, row in enumerate(baseline_run["trace"])}
    evidence = []
    for item in selected:
        row = {key: item.get(key) for key in ("id", "step", "claim", "evidence", "validity", "feasibility")}
        row["trace_index"] = step_indices.get(row["step"]) if isinstance(row["step"], str) else None
        evidence.append(row)
    if "component_roles" in route and not roles and "new_component_role" not in route:
        raise ValueError("Change needs an authorized existing or new component")
    reviewed = route.get("reviewed_plan", {})
    limits = {"instruction_only_step": reviewed["step"]} if reviewed.get("instruction_only") else {}
    return {**limits, "case_id": case_id, "case_evidence": evidence, "new_component_role": route.get("new_component_role"),
            "expected_behavior": route.get("expected_behavior") or route["hypothesis"],
            "risk": route.get("risk") or route["falsifier"], "component_roles": roles, "preserve": frozen_rules}


def repair_record(case):
    """Project checkpoint evidence in patch processing order, including older runs."""
    by_id = {item["id"]: item for item in case.get("items", [])}
    experiment = case.get("experiment", {})
    ids = experiment.get("ids")
    if ids is None:
        ids = [key for key, item in by_id.items() if item.get("repair_attempted")]
    changes = []
    for key in ids:
        item = by_id.get(key, {})
        proposal = item.get("proposal") or {}
        change = {"id": key, "step": item.get("step"), "claim": item.get("claim"),
                  "repair_attempted": item.get("repair_attempted"), "status": item.get("status"),
                  "patch_reason": proposal.get("reason"), "expected_check": proposal.get("check"),
                  "reason": item.get("reason"), "audit": item.get("audit")}
        if item.get("repair_plan"):
            change["repair_step"] = repair_step_id(item)
        if "edits" in proposal:
            change["edits"] = proposal["edits"]
        if "patch_failure" in item:
            change["failure"] = item["patch_failure"]
        changes.append(change)
    record = {"repair_attempted": case.get("repair_attempted"), "outcome": case.get("repair_outcome"),
              "reason": case.get("reason"), "side_effects": case.get("side_effects", []), "changes": changes}
    replans = {key: item["replanning"] for key, item in by_id.items() if "replanning" in item}
    if replans:
        record["replanning"] = replans
    if experiment.get("deferred_reasons"):
        record["deferred_reasons"] = experiment["deferred_reasons"]
    for key in ("repair_stage", "probe_mode", "before_output", "probe_error", "preservation_checks",
                "diagnostic_decision", "diagnostic_match", "frozen_diagnostic", "candidate_diagnostic", "trial_feasibility",
                "intervention_check", "incomplete", "marker_move", "repair_steps", "verified_ids", "covered_ids"):
        if key in case:
            record[key] = case[key]
    if "output" in case.get("probe", {}):
        record["after_output"] = case["probe"]["output"]
    return record


def prior_repairs(history):
    records = []
    for previous in history:
        own = previous["own"]
        if not own.get("repair_attempted"):
            continue
        records.append({"round": previous["round"], "rubric_version": previous["rubric_version"],
                        **repair_record(own)})
    return records


def check_preservation(contract, before_output, after_output, *, before_trace=(), after_trace=()):
    """Compare every protected path of a contract with the same path of the new output."""
    checks = []
    for rule in contract["preserve"]:
        unavailable = {}
        try:
            before = (rule["frozen_value"] if "frozen_value" in rule
                      else protected_value(before_output, rule, trace=before_trace))
            passed = same_output(before, protected_value(after_output, rule, trace=after_trace))
        except ValueError as error:
            passed = False
            unavailable["error"] = str(error)
        checks.append({"path": rule["path"], "reason": rule["reason"], "passed": passed,
                       "source": rule.get("source", "unspecified"),
                       **unavailable,
                       **{k: rule[k] for k in ("step", "source_evidence", "owner_item") if k in rule}})
    return checks


async def review_repair(call, spec, case, before_plan, after_plan, before_output, after_output, case_result,
                        *, before_trace=(), after_trace=(), profile_trial=None, regression_checks=(),
                        composition_scope=None):
    """Evaluate one frozen intervention on a probe or on an independently assembled plan."""
    contract = case_result["intervention"]
    checks = check_preservation(contract, before_output, after_output, before_trace=before_trace,
                                after_trace=after_trace)
    items = case_result["items"]
    experiment = case_result["experiment"]
    if "verified_ids" in case_result:
        experiment = {**experiment, "ids": [*case_result["verified_ids"], *case_result.get("covered_ids", [])]}
    experiment = {**experiment, "preserve": contract["preserve"]}
    payload = {
        **({"profile_trial": profile_trial} if profile_trial is not None else {}),
        **({"composition_scope": composition_scope} if composition_scope is not None else {}),
        **({"step_context": case_result["step_context"]} if "step_context" in case_result else {}),
        "spec": spec, "input": case["input"], "experiment": experiment,
        "required_item_ids": [row["id"] for row in items],
        "checklist": [{k: v for k, v in row.items() if k not in ("audit", "replanning")} for row in items],
        "baseline_pipeline": before_plan, "candidate_pipeline": after_plan,
        "before_output": before_output, "after_output": after_output,
        "intervention": contract, "preservation_checks": checks,
    }
    if regression_checks:
        case_id = case["id"]
        before_failures, after_failures = (
            regression_failures(regression_checks, [case], {case_id: {"output": output}}).get(case_id, [])
            for output in (before_output, after_output)
        )
        relevant = set(before_failures) | set(after_failures)
        if relevant:
            payload["advisory_regression_checks"] = {
                "before_failures": before_failures, "after_failures": after_failures,
                "checks": [rule for rule in regression_checks if rule["check_id"] in relevant],
            }
    audit = await call("R8", payload)
    try:
        verdicts, effects = read_audit(audit, items)
    except ValueError as error:
        active = case_result.get("step_context", {}).get("active_item")
        if not any(row["id"] == active and "replanning" in row for row in items) or getattr(call, "remaining", 1) == 0:
            raise
        audit = await call("R8", {**payload, "response_format_error": str(error)})
        verdicts, effects = read_audit(audit, items)
    for check in checks:
        if not check["passed"]:
            location = f"step {check['step']!r}" if "step" in check else "final output"
            effects.append(f"Protected path {check['path']!r} in {location} failed: {check['reason']}")
    selected = set(experiment["ids"])
    reflected = {row["id"] for row in items if row["status"] in ("applied", "covered")
                 and verdicts[row["id"]]["status"] == "reflected"}
    if effects or any(v["status"] == "regressed" for v in verdicts.values()):
        reason = "R8 or a preservation check found regressions or out-of-scope changes"
        passed = False
    elif not selected or not selected <= reflected:
        reason = "The selected experiment was not fully applied and verified"
        passed = False
    else:
        reason = "Selected repairs are reflected and preservation checks passed"
        passed = True
    return {"passed": passed, "reason": reason, "items": verdicts, "side_effects": effects,
            "preservation_checks": checks}


async def item_proposal(call, spec, case, plan, run, route, item, contract, previous, verified_items, rejection=None,
                        experience=()):
    tools = route.get("existing_tools", {})
    if item["id"] in tools:
        request = tools[item["id"]]
        if not isinstance(request, dict) or request.get("op") not in {"strip", "select", "join", "replace"}:
            raise ValueError("Unsupported direct tool")
        step = {k: request[k] for k in ("id", "op", "arg", "sources")}
        return {"edits": [{"index": len(plan["steps"]), "before": None, "after": step}],
                "check": required_text(request, "check"), "reason": required_text(request, "reason")}
    return await call("R7", {
        "mode": "patch", "spec": spec, "input": case["input"], "actual_output": run["output"],
        **({"rejected_proposal": rejection} if rejection else {}),
        "experiment": {**route, "ids": [item["id"]]},
        "authorized_item": {k: v for k, v in item.items() if k != "required_fact"},
        "pipeline": plan, "intervention": contract, "prior_repairs": previous, "verified_items": verified_items,
        **({"experience": lessons} if (lessons := select_lessons(experience, {item.get("need")}, 3,
                                                                 kinds=("item_repair",))) else {}),
    })


def check_edit_authorization(contract, edits):
    target = contract.get("instruction_only_step")
    if target:
        if len(edits) == 1:
            before, after = edits[0]["before"], edits[0]["after"]
            if (before and after and before["id"] == target and before["op"] == "llm"
                    and target in contract["component_roles"] and before == {**after, "arg": before["arg"]}
                    and before["arg"] != after["arg"]):
                return
        raise ValueError(f"Only the {target} instruction may change")
    if contract["component_roles"] or contract["new_component_role"]:
        for edit in edits:
            if edit["before"] is None:
                if not contract["new_component_role"]:
                    raise ValueError("No new component was authorized")
            elif edit["before"]["id"] not in contract["component_roles"]:
                raise ValueError(f"Unauthorized change to step {edit['before']['id']}")


def audit_contract(contracts, releasing=(), *, reviewed_paths=None):
    """Build a trial-local view of protections. Rejected trials never mutate accepted contracts."""
    if releasing:
        released = {owner: path_identities((reviewed_paths or {}).get(owner, [])) for owner in releasing}
        contracts = {key: {**contract, "preserve": [rule for rule in contract["preserve"]
                                                   if path_identity(rule) not in released.get(rule.get("until_item"), ())]}
                     for key, contract in contracts.items()}
    if len(contracts) == 1:
        return next(iter(contracts.values()))
    merged = {**next(reversed(contracts.values())), "per_item": contracts, "preserve": [], "case_evidence": []}
    for contract in contracts.values():
        merged["case_evidence"].extend(contract["case_evidence"])
        for rule in contract["preserve"]:
            if rule not in merged["preserve"]:
                merged["preserve"].append(rule)
    return merged


def verified_prefix(plan, candidate, run):
    """Freeze the verified parent's outputs up to the first changed step of the local experiment."""
    count = 0
    for before, after in zip(plan["steps"], candidate["steps"]):
        if before != after:
            break
        count += 1
    if not count:
        return None
    trace = run.get("trace", [])
    prefix = trace[:count]
    if len(prefix) != count or any("error" in row or "output" not in row for row in prefix):
        raise ValueError("Local probe lacks a complete upstream trace for the unchanged steps")
    if (len(trace) == len(plan["steps"]) and "execution_error" not in run
            and not same_output(trace[-1].get("output"), run["output"])):
        raise ValueError("Local probe's parent output does not match its execution trace")
    # execute validates each saved operation, source order and input value before reusing its output.
    return prefix


async def change_candidate(call, spec, case, base, baseline_run, route, selected, result, run_pipeline, history,
                           *, item_routes=None, verify_step=None, experience=(), regression_checks=()):
    """Advance the working plan only after the individual patch passes its independent checks."""
    current_plan, current_run = base, baseline_run
    contracts = {}
    verified = result["verified_ids"] = []
    covered = result["covered_ids"] = []
    collateral = {}
    steps = result["repair_steps"] = []
    previous = prior_repairs(history)
    applied = []
    verified_items = []
    original_decision = result.get("diagnostic_decision")
    selected_ids = {i["id"] for i in selected}
    release_paths = {i["id"]: i["repair_plan"].get("output_paths", []) for i in selected
                     if i.get("plan_review", {}).get("status") == "aligned"
                     and not i["repair_plan"].get("duplicate_of")}
    reviewed_paths = dict(release_paths)
    queue = deque(enumerate(selected))
    routes = dict(item_routes) if item_routes is not None else {i["id"]: route for i in selected}
    can_reuse = any("repair_template" in lesson for lesson in experience)
    past_reuses = {(entry["memory_reuse"].get("step"), entry["memory_reuse"].get("need"))
                   for round_ in history for entry in round_["own"].get("repair_steps", [])
                   if "memory_reuse" in entry}
    reuse_failures = {}

    def retry_without_memory(index, item, entry, stage, reason):
        reuse_failures[item["id"]] = {"outcome": "rejected", "stage": stage, "reason": reason,
                                      "step": repair_step_id(item), "need": item.get("need")}
        steps.remove(entry)
        item.pop("proposal", None)
        queue.appendleft((index, item))

    async def retry_blocked(index, item, entry, contract, blocker):
        if structure_locked(spec) and not any(s["op"] == "llm" and s["id"] != repair_step_id(item)
                                              for s in current_plan["steps"]):
            entry["replan_skipped"] = "The pipeline structure is locked and no other model instruction can be edited."
            return
        prior = [rule for prior_contract in contracts.values() for rule in prior_contract["preserve"]]
        prior.extend({**(ref if isinstance(ref, dict) else {"path": ref}),
                      "source": "verified_repair", "owner_item": row["id"]}
                     for row in selected if row["id"] in verified
                     for ref in row["repair_plan"].get("output_paths", []))
        alternative = await alternative_route(call, spec, case, current_plan, current_run, item,
                                              routes[item["id"]], contract, prior, blocker,
                                              verified_items=verified_items, reserve=2 * (len(selected) - index - 1))
        if item.get("replanning", {}).get("incomplete"):
            result["incomplete"] = entry["incomplete"] = True
        if alternative:
            routes[item["id"]] = alternative
            reviewed_paths[item["id"]] = release_paths[item["id"]] = item["repair_plan"].get("output_paths", [])
            queue.appendleft((index, item))
            entry["retry_scheduled"] = True

    while queue:
        index, item = queue.popleft()
        key = item["id"]
        if index:
            release_paths.pop(selected[index - 1]["id"], None)
        entry = {"id": key, "outcome": "unattempted"}
        if key in reuse_failures:
            entry["memory_reuse"] = reuse_failures[key]
        steps.append(entry)
        trial = {"candidate": None, "before_output": baseline_run["output"]}
        stage = "authorization"
        cached = None
        try:
            item_route = routes[key]
            tools = item_route.get("existing_tools", {})
            if not isinstance(tools, dict) or set(tools) - selected_ids:
                raise ValueError("Existing-tool requests must address selected item IDs")
            contract = intervention_contract(item_route, [item], current_plan, case["id"], current_run,
                                             release_paths=release_paths)
            cumulative = {**contracts, key: contract}
            trial["intervention"] = audit_contract(cumulative, [*verified, key], reviewed_paths=reviewed_paths)
            item_route = {**item_route, "preserve": trial["intervention"]["preserve"]}
            rejection = None
            if (can_reuse and key not in tools and key not in reuse_failures
                    and (repair_step_id(item), item.get("need")) not in past_reuses):
                cached = reused_proposal(experience, current_plan, item, case, contract)
            for attempt in range(2):
                stage = "proposal"
                proposal = cached or await item_proposal(
                    call, spec, case, current_plan, current_run, item_route, item, trial["intervention"],
                    previous, list(verified_items), rejection, experience=experience)
                item["repair_attempted"] = True
                if not isinstance(proposal, dict):
                    raise ValueError("A repair proposal must be an object")
                item["proposal"] = proposal
                reason = required_text(proposal, "reason")
                required_text(proposal, "check")
                if proposal.get("edits") == []:
                    break
                stage = "assembly" if verified else "baseline_validation"
                try:
                    plan = splice_pipeline(current_plan, proposal.get("edits"))
                    stage = "authorization"
                    check_edit_authorization(contract, proposal["edits"])
                    if structure_locked(spec) and pipeline_structure(plan) != pipeline_structure(current_plan):
                        raise ValueError("The pipeline structure is locked: change only an existing step's arg "
                                         "or examples, without adding, removing, reordering or rewiring steps "
                                         "or changing an op, when, each or samples")
                    if item_route.get("reviewed_plan", {}).get("wiring"):
                        check_replanned_patch(current_plan, plan, item_route["reviewed_plan"])
                    # Generated code runs its own examples before it sees a project case.
                    await verify_new_code(current_plan, plan)
                    break
                except ValueError as error:
                    if stage != "authorization" and not isinstance(error, CodeStepError):
                        raise
                    remaining = getattr(call, "remaining", None)
                    if (cached or attempt or key in tools
                            or isinstance(remaining, int) and remaining < 2 * (len(selected) - index)):
                        raise
                    rejection = {"reason": str(error), "edits": proposal["edits"]}
                    entry["rejected_proposal"] = rejection
            if not proposal["edits"]:
                item["reason"] = entry["reason"] = reason
                entry.update(outcome="rejected", stage=stage)
                if not verified:
                    result["reason"] = reason
                await retry_blocked(index, item, entry, contract, {"stage": "proposal", "reason": reason})
                continue

            stage = "probe"
            prefix = verified_prefix(current_plan, plan, current_run)
            mode = "end_to_end"
            if prefix:
                mode = "frozen_parent" if len(prefix) == len(current_plan["steps"]) else "frozen_prefix"
            trial.update(proposed_pipeline=plan, probe_mode=mode)
            kwargs = {"reuse_prefix": prefix} if prefix is not None else {}
            probe = await run_pipeline(plan, case["input"], **kwargs)
            trial["probe"] = probe
            if "execution_error" in probe:
                raise ValueError(f"Candidate probe failed: {probe['execution_error']}")
            entry.update(before_output=current_run["output"], after_output=probe["output"])
            stage = "audit"
            # R8 compares the full sequence to the original and the active edit to its immediate parent.
            audited_ids = [*verified, *covered, key]
            audit_case = {"intervention": trial["intervention"], "experiment": {**item_route, "ids": audited_ids},
                          "items": [{**row, "status": "applied"} if row["id"] == key else row
                                    for row in result["items"]],
                          "step_context": {"active_item": key, "prior_verified_ids": [*verified, *covered],
                                           "frozen_upstream_steps": [r["id"] for r in prefix or ()],
                                           "step_before_pipeline": current_plan, "step_before_output": current_run["output"]}}
            if current_run.get("execution_error"):
                audit_case["step_context"]["before_rejection"] = rejection_evidence(current_run, repair_step_id(item))
            report = await review_repair(call, spec, case, base, plan, baseline_run["output"], probe["output"],
                                         audit_case, before_trace=baseline_run["trace"], after_trace=probe["trace"],
                                         regression_checks=regression_checks)
            entry["audit"] = report
            trial.update(side_effects=report["side_effects"], preservation_checks=report["preservation_checks"],
                         reason=report["reason"])
            output_check = (item.get("need") in {"format", "preserve_content", "missing_fact"}
                            and base["steps"][-1]["id"] in (item.get("step"), repair_step_id(item))
                            and "execution_error" not in current_run)
            if report["passed"] and (cached or output_check) and same_output(current_run["output"], probe["output"]):
                # A no-op on the observed output cannot establish that this patch fixed the defect.
                if not cached and key in collateral and verify_step is None:
                    reason = f"Earlier verified repair {collateral[key]} already satisfies this output check."
                    covered.append(key)
                    contracts[key] = contract
                    result["intervention"] = audit_contract(contracts, verified, reviewed_paths=reviewed_paths)
                    item.update(status="covered", audit=report["items"][key], reason=reason)
                    entry.update(outcome="covered", stage=stage, reason=reason, covered_by=collateral[key])
                    continue
                trial["reason"] = "The verified parent and proposed patch have identical output for this output check."
            elif report["passed"]:
                trial["candidate"] = plan
                if verify_step is not None:
                    stage = "diagnostic"
                    trial["prior_verified_ids"] = list(verified)
                    await verify_step(item, trial)
                    trial.pop("prior_verified_ids")
                    for field in ("candidate_diagnostic", "intervention_check", "diagnostic_decision"):
                        if field in trial:
                            entry[field] = trial[field]
            if cached:
                if trial["candidate"] is None:
                    retry_without_memory(index, item, entry, stage, trial["reason"])
                    continue
                entry["memory_reuse"] = {"outcome": "verified", "step": repair_step_id(item), "need": item.get("need")}
            if trial["candidate"] is not None:
                current_plan, current_run = plan, probe
                contracts[key] = contract
                collateral = {other: key for other, disposition in report["items"].items()
                              if other not in audited_ids and disposition["status"] == "reflected"
                              and not same_output(baseline_run["output"], probe["output"])}
                verified.append(key)
                applied.append((key, proposal["edits"]))
                verified_items.append({"id": key, "claim": item["claim"], "check": proposal["check"]})
                item.update(status="applied", reason=reason)
                for row in result["items"]:
                    if row["id"] in verified or "audit" not in row:
                        row["audit"] = report["items"][row["id"]]
                entry.update(outcome="verified", reason=trial["reason"])
                if item_route.get("reviewed_plan", {}).get("wiring"):
                    result["experiment"] = {**routes[key], "ids": [i["id"] for i in selected]}
            else:
                item.update(status="deferred", audit=report["items"][key], reason=trial["reason"])
                entry.update(outcome="rejected", reason=trial["reason"])
                failed = [r for r in report["preservation_checks"] if not r["passed"]]
                if failed and any(r.get("source") == "experiment" for r in failed):
                    await retry_blocked(index, item, entry, contract,
                                        {"stage": "preservation", "reason": report["reason"], "failed": failed})
        except Exception as error:
            # Budget, tool and role errors can stop one item without losing an earlier verified result.
            budget = isinstance(error, BudgetExceeded)
            if cached and not budget:
                retry_without_memory(index, item, entry, stage, str(error))
                continue
            if stage == "proposal" and not budget:
                item["repair_attempted"] = True
            failure = {"stage": stage, "type": type(error).__name__}
            if isinstance(error, PatchPreconditionError):
                failure.update(error.details)
                writer = previous_patch_writer(applied, item["proposal"]["edits"], error.details)
                if writer is not None:
                    failure["previous_writer"] = writer
            item.update(status="deferred", reason=f"Repair withheld during {stage}: {error}", patch_failure=failure)
            entry.update(outcome="rejected" if item["repair_attempted"] else "unattempted", reason=item["reason"],
                         failure=failure)
            trial.update(candidate=None, reason=item["reason"])
            # A proposal request that failed to complete is no rejection of the repair; a reply that fails its checks
            # raises ValueError instead.
            if (budget or stage in ("probe", "audit", "diagnostic")
                    or stage == "proposal" and isinstance(error, (RuntimeError, OSError))):
                trial["incomplete"] = True
            if stage == "probe":
                trial["probe_error"] = {"type": type(error).__name__, "reason": str(error)}
                if isinstance(error, PipelineExecutionError):
                    trial["probe_error"].update(step=error.step_id, trace=error.trace)
                elif budget and getattr(error, "trace", None):
                    trial["probe_error"].update(step=error.trace[-1]["id"], trace=error.trace)
                entry["probe_error"] = trial["probe_error"]
        if trial.get("incomplete"):
            result["incomplete"] = entry["incomplete"] = True
        entry["stage"] = stage
        # Project the verified tip (or the failed attempt when none passed) for legacy readers.
        if not verified or entry["outcome"] == "verified":
            for name in ("probe", "probe_error", "probe_mode", "side_effects", "preservation_checks",
                         "candidate_diagnostic", "intervention_check"):
                if name not in trial:
                    result.pop(name, None)
            if entry["outcome"] == "verified" and "diagnostic_decision" not in trial:
                if original_decision is None:
                    result.pop("diagnostic_decision", None)
                else:
                    result["diagnostic_decision"] = original_decision
            result.update(trial, repair_stage=stage)


async def evaluator_audit(call, spec, case, baseline_run):
    """Repeat the same absolute assessment on frozen evidence with a fresh judge context."""
    original = baseline_run["grade"]
    audit = {"baseline_grade": original, "frozen_output": baseline_run["output"],
             "rubric_version": spec.get("rubric_version", 1)}
    if "execution_error" in baseline_run:
        return {**audit, "status": "stable", "independent_grade": original,
                "reason": "The execution trace fixes the failure disposition."}
    try:
        repeat = await grade_output(call, spec, case, baseline_run["output"],
                                    evidence=grading_evidence(baseline_run))
        status = repeat_status(original, repeat)
        return {**audit, "status": status, "independent_grade": repeat,
                "reason": "Frozen-output grades agree." if status == "stable" else "Frozen-output grades disagree."}
    except Exception as error:
        return {**audit, **grade_error(error), "status": "error", "reason": f"Frozen-output regrade incomplete: {error}"}


def read_item_plan(raw, key, item, steps, base, confirmed):
    plan = {field: required_text(raw, field) for field in ("step", "action", "expected_behavior", "falsifier")}
    if plan["step"] not in steps:
        raise ValueError("Repair plan must target an existing pipeline step")
    for field in ("new_component_role", "duplicate_of"):
        if field in raw and raw[field] is not None:
            plan[field] = required_text(raw, field)
    if "preserve" in raw:
        plan["preserve"] = merge_preservation(raw["preserve"])
        for rule in plan["preserve"]:
            if "step" in rule and rule["step"] not in steps:
                raise ValueError(f"Unknown preservation step {rule['step']!r}")
    if "output_paths" in raw:
        paths = raw["output_paths"]
        identities = path_identities(paths, steps=steps, allow_root=False)
        if any(isinstance(key, str) and not key.strip() for _, path in identities for key in path):
            raise ValueError("output_paths must name the intended output fields")
        plan["output_paths"] = deepcopy(paths)
    if "existing_tool" in raw and raw["existing_tool"] is not None:
        tool = raw["existing_tool"]
        if (not isinstance(tool, dict) or tool.get("op") not in {"strip", "select", "join", "replace"}
                or set(tool) != {"id", "op", "sources", "arg", "check", "reason"}
                or not plan.get("new_component_role")):
            raise ValueError("Invalid direct-tool append in plan")
        step = {k: tool[k] for k in ("id", "op", "sources", "arg")}
        validate_pipeline({"steps": [*base["steps"], step]})
        required_text(tool, "check")
        required_text(tool, "reason")
        plan["existing_tool"] = deepcopy(tool)
    representative = plan.get("duplicate_of")
    if representative is not None and (representative not in confirmed or representative == key):
        raise ValueError("Invalid duplicate representative")
    return plan


async def plan_confirmed_items(call, spec, case, base, run, items):
    """Draft for every confirmed finding, recover omitted entries, then review scope independently."""
    confirmed = {item["id"]: item for item in items if item["validity"]["status"] == "confirmed"}
    if not confirmed:
        return
    runtime = execution_evidence(run)
    visible = json.dumps([case["input"], runtime], ensure_ascii=False)
    symptoms = []
    for key, item in confirmed.items():
        symptom = {"id": key, **runtime_issue(item, base, visible)}
        symptom.update({k: v for k, v in blind_allegation(item, case, run).items() if k == "claim"})
        symptoms.append(symptom)
        item.pop("repair_plan", None)
        item["plan_review"] = {"status": "unavailable", "reason": "No complete plan was reviewed."}
    steps = {s["id"]: s for s in base["steps"]}
    proposals = []
    # What accepted and rejected design outputs show about the way to move; a hint for the plan, never a finding.
    hints = directions(spec, ("preference", "scope", *DIRECTION))
    try:
        pending = symptoms
        for attempt in range(2):
            payload = {"mode": "plan_confirmed_items", "guide": spec["guide"], "input": case["input"],
                       "actual": runtime, "pipeline": base, "checklist": pending, "allowed_operation_ids": sorted(OPS)}
            if hints:
                payload["directions"] = hints
            if attempt:
                payload["previous_plan_errors"] = {row["id"]: confirmed[row["id"]]["plan_review"]["reason"]
                                                   for row in pending}
            try:
                response = await call("R6", payload)
            except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
                for row in pending:
                    confirmed[row["id"]]["plan_review"]["reason"] = f"R6 planning unavailable: {error}"
                break
            plans = response.get("repair_plans") if isinstance(response, dict) else None
            requested = {row["id"] for row in pending}
            malformed = not isinstance(plans, dict)
            # A plan under a key nobody asked for is never used, so it does not cost the requested plans.
            unrequested = [] if malformed else sorted(str(key) for key in set(plans) - requested)
            missing = []
            for symptom in pending:
                key = symptom["id"]
                item = confirmed[key]
                try:
                    if malformed or key not in plans:
                        raise ValueError("R6 plans must be keyed by the requested finding IDs"
                                         + ("" if malformed else f": no plan under {key!r}")
                                         + (f", unrequested keys {unrequested}" if unrequested else ""))
                    plan = read_item_plan(plans.get(key), key, item, steps, base, confirmed)
                    if (item["step"] in steps and plan["step"] != item["step"] and not plan.get("new_component_role")
                            and steps[plan["step"]]["op"] == "llm"):
                        plan["instruction_only"] = True
                    item["repair_plan"] = plan
                    proposals.append({"id": key, "finding": {k: item[k] for k in ("step", "claim", "evidence") if k in item},
                                      "plan": plan})
                except (ValueError, TypeError, KeyError) as error:
                    item["plan_review"]["reason"] = f"Plan unavailable: {error}"
                    missing.append(symptom)
            remaining = getattr(call, "remaining", None)
            if not missing or (isinstance(remaining, int) and remaining < 2):
                break
            pending = missing
        roots = {p["id"] for p in proposals if not p["plan"].get("duplicate_of")}
        for proposal in proposals[:]:
            representative = proposal["plan"].get("duplicate_of")
            if representative is not None and representative not in roots:
                confirmed[proposal["id"]]["plan_review"]["reason"] = "Duplicate plan lacks a valid nonduplicate representative."
                proposals.remove(proposal)
        if not proposals:
            return
        response = await call("PLAN_REVIEW", {"guide": spec["guide"], "items": proposals})
        rows = response.get("items") if isinstance(response, dict) else None
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("Expected one scope review per submitted plan")
        reviewed = {required_text(row, "id").strip(): row for row in rows}
        if len(rows) != len(reviewed) or set(reviewed) != {p["id"] for p in proposals}:
            raise ValueError("Scope review IDs do not match the proposed plans")
        for key, row in reviewed.items():
            status = row["status"].strip() if isinstance(row.get("status"), str) else None
            if status in ("aligned", "out_of_scope", "unclear") and isinstance(row.get("reason"), str) and row["reason"].strip():
                confirmed[key]["plan_review"] = {"status": status, "reason": row["reason"]}
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
        for item in confirmed.values():
            if item["plan_review"]["status"] == "unavailable":
                item["plan_review"]["reason"] = f"Plan or scope review unavailable: {error}"


def reviewed_route(item, authorization=None):
    """Carry the reviewed proposal into R5/R7 while retaining any narrower router contract."""
    plan = item["repair_plan"]
    fresh = authorization is None
    if fresh:
        authorization = {"route": "change", "reason": item["plan_review"]["reason"],
                         "component_roles": {plan["step"]: plan["action"]}, "preserve": [],
                         "risk": "Check existing behavior outside this finding."}
        if plan.get("new_component_role"):
            authorization["new_component_role"] = plan["new_component_role"]
    roles = authorization.get("component_roles", {})
    route = {**authorization, "ids": [item["id"]], "reviewed_plan": plan, "hypothesis": plan["action"],
             "expected_behavior": plan["expected_behavior"], "falsifier": plan["falsifier"],
             "preserve": merge_preservation(authorization.get("preserve", []), plan.get("preserve", [])),
             "component_roles": {plan["step"]: plan["action"]} if plan["step"] in roles else {}}
    if plan.get("new_component_role") and authorization.get("new_component_role"):
        route["new_component_role"] = plan["new_component_role"]
    else:
        route.pop("new_component_role", None)
    # Only reuse a direct operation that was itself reviewed under the allowed append surface.
    direct = plan.get("existing_tool")
    authorized = authorization.get("existing_tools", {}).get(item["id"])
    if "new_component_role" in route and direct and (fresh or authorized == direct):
        route["existing_tools"] = {item["id"]: direct}
    else:
        route.pop("existing_tools", None)
    return route


async def focused_repair_plan(call, case, base, baseline_run, item):
    plan = reviewed_route(item)
    if item["feasibility"]["status"] == "unknown":
        if item.get("trial_feasibility"):
            return None
        runtime = execution_evidence(baseline_run)
        trial = {"mode": "trial_feasibility", "input": case["input"], "pipeline": base, "observed": runtime,
                 "repair_step": item["repair_plan"]["step"], "experiment": plan["hypothesis"],
                 "expected_behavior": plan["expected_behavior"], "inspect_prerequisites": True,
                 "allowed_operation_ids": sorted(OPS)}
        feasible = await verdict(call, "R5", trial, {"possible", "unknown", "impossible"}, operational_prerequisites)
        item["trial_feasibility"] = feasible
        if feasible["status"] != "possible":
            item["reason"] = feasible["reason"]
            return None
        item["initial_feasibility"], item["feasibility"] = item["feasibility"], feasible
    return plan


async def redirected_feasibility(call, case, base, baseline_run, item):
    plan = item["repair_plan"]
    target = next(s for s in base["steps"] if s["id"] == plan["step"])
    runtime = execution_evidence(baseline_run)
    values = {"input": case["input"], **{r["id"]: r["output"] for r in runtime["trace"] if "output" in r}}
    missing = [k for k in target["sources"] if k not in values]
    if missing:
        return {"status": "unknown", "reason": f"No observed input for repair step: {missing}"}
    trial = {"mode": "trial_feasibility", "repair_step": target["id"], "finding_step": item["step"],
             "source_values": {k: values[k] for k in target["sources"]},
             "pipeline": base, "observed": runtime, "experiment": plan["action"],
             "expected_behavior": plan["expected_behavior"], "inspect_prerequisites": True,
             "allowed_operation_ids": ["llm"] if plan.get("instruction_only") else sorted(OPS)}
    feasible = await verdict(call, "R5", trial, {"possible", "unknown", "impossible"}, operational_prerequisites)
    if feasible["status"] == "possible" and plan.get("instruction_only") and (
            feasible["prerequisites"]["operation"] != "llm"
            or feasible["prerequisites"]["operation_status"] != "available"):
        feasible = {"status": "unknown", "reason": "R5 did not establish an instruction-only repair."}
    return feasible


async def stage_plan(call, spec, case, base, baseline_run, result):
    """Draft one repair plan per confirmed finding and have each reviewed. Returns the executable item IDs."""
    items = result["items"]
    await plan_confirmed_items(call, spec, case, base, baseline_run, items)
    aligned = [item["id"] for item in items if item.get("plan_review", {}).get("status") == "aligned"
               and not item["repair_plan"].get("duplicate_of")]
    # The initial R5 verdict assessed the observation step. Check a different edit target before routing.
    for item in items:
        if item["id"] not in aligned or item["step"] == repair_step_id(item):
            continue
        feasible = await redirected_feasibility(call, case, base, baseline_run, item)
        item.update(initial_feasibility=item["feasibility"], feasibility=feasible, trial_feasibility=feasible)
        item["reason"] = feasible["reason"]
    if any(i.get("plan_review", {}).get("status") == "unavailable" for i in items):
        result["incomplete"] = True
    return aligned


async def stage_route(call, spec, case, base, baseline_run, run_pipeline, routing, result, actionable, aligned):
    """Choose the case's experiment. Returns ({item id: reviewed route}, {item id: diagnostic guard}) to repair."""
    items = result["items"]
    aligned = set(aligned)
    decision = await call("R6", {**routing, "baseline_trace": execution_evidence(baseline_run)["trace"]})
    if isinstance(decision, dict) and isinstance(decision.get("ids"), list):
        decision = {**decision, "ids": [i.strip() if isinstance(i, str) else i for i in decision["ids"]]}
    if decision.get("route") == "change":
        selected = selected_items(decision, items)
        ids = [i["id"] for i in selected if i["id"] in aligned and i["feasibility"]["status"] == "possible"]
        if ids != decision["ids"]:
            decision = {**decision, "route": "change" if ids else "defer", "ids": ids,
                        "reason": "Change requires a confirmed and feasible finding with an independently aligned, nonduplicate plan."}
            if "existing_tools" in decision:
                decision["existing_tools"] = {k: v for k, v in decision["existing_tools"].items() if k in ids}
    first = await prepare_route(call, spec, case, base, baseline_run, run_pipeline, decision, result, actionable)
    plans = {}
    guards = {}

    def remember(prepared, row):
        route, selected, config = prepared
        for item in selected:
            if item["id"] in aligned:
                if item["repair_plan"].get("wiring") and route.get("reviewed_plan") == item["repair_plan"]:
                    plans[item["id"]] = route
                else:
                    plans[item["id"]] = reviewed_route(item, route)
        if config:
            matched = row.get("diagnostic_match", {}).get("item_id") or selected[0]["id"]
            guards[matched] = config

    if first:
        remember(first, result)
    # A separate experiment accounts for its named findings. Sibling repairs still get their turn.
    initial_kind = decision["route"]
    separate_experiment = initial_kind in ("observe", "rubric_gap", "evaluator", "restructure")
    considered = set(decision["ids"]) if separate_experiment or initial_kind == "diagnostic" else set()
    if initial_kind == "change" and not first and not result.get("diagnostic_match"):
        # Without a match decision the project guard still covers all selected items on its step.
        guard_step = spec.get("frozen_diagnostic", {}).get("repair_step")
        considered.update(i["id"] for i in items if guard_step in (i["step"], repair_step_id(i)) and i["id"] in decision["ids"])
    if result.get("diagnostic_match", {}).get("item_id"):
        considered.add(result["diagnostic_match"]["item_id"])
    if not first:
        for item in items:
            if item["id"] in considered:
                item["reason"] = result["reason"]
                item["repair_planning"] = {"outcome": "deferred", "reason": result["reason"]}
    for item in items:
        key = item["id"]
        if key in plans or key in considered or key not in aligned:
            continue
        if item["feasibility"].get("incomplete"):
            continue
        if (separate_experiment or initial_kind == "keep" and spec.get("frozen_diagnostic")) and (
                item["feasibility"]["status"] != "possible"):
            # The primary experiment has precedence while this item's prerequisites are unresolved.
            item["reason"] = item["feasibility"]["reason"]
            item["repair_planning"] = {"outcome": "deferred", "reason": item["reason"]}
            continue
        remaining = getattr(call, "remaining", None)
        if isinstance(remaining, int) and remaining <= 2 * len(plans):
            item["reason"] = "Insufficient remaining requests to plan another repair and review the queued items."
            result["incomplete"] = True
            continue
        focus = {"items": [item], "candidate": None}
        try:
            plan = None
            if item["feasibility"]["status"] != "impossible":
                plan = await focused_repair_plan(call, case, base, baseline_run, item)
                if plan:
                    plan["preserve"] = merge_preservation(plan["preserve"], decision.get("preserve", []))
            failure = item.get("trial_feasibility", item["feasibility"])
            if plan is None and not failure.get("incomplete"):
                initial = reviewed_route(item)
                initial["preserve"] = merge_preservation(initial["preserve"], decision.get("preserve", []))
                contract = intervention_contract(initial, [item], base, case["id"], baseline_run)
                plan = await alternative_route(call, spec, case, base, baseline_run, item, initial, contract, [],
                                               {"stage": "feasibility", "reason": failure["reason"]},
                                               reserve=2 * len(plans))
                if plan is None and "replanning" in item:
                    item["reason"] = item["replanning"].get("reason", failure["reason"])
            if plan:
                prepared = await prepare_route(call, spec, case, base, baseline_run, run_pipeline, plan, focus, [item])
                if prepared:
                    remember(prepared, focus)
                else:
                    item["reason"] = focus["reason"]
            item["repair_planning"] = {"outcome": "queued" if key in plans else "deferred", "reason": item["reason"]}
            if focus.get("frozen_diagnostic"):
                item["repair_planning"]["diagnostic"] = focus["frozen_diagnostic"]
            if (focus.get("incomplete") or item.get("trial_feasibility", {}).get("incomplete")
                    or item.get("replanning", {}).get("incomplete")):
                result["incomplete"] = True
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
            result["incomplete"] = True
            item["repair_planning"] = {"outcome": "unavailable", "reason": str(error)}
            item["reason"] = f"Item repair plan unavailable: {error}"
    if not plans:
        if initial_kind == "keep" and not spec.get("frozen_diagnostic") and any(
                i["validity"]["status"] == "confirmed" for i in items):
            result["route"] = "defer"
        return {}, {}
    return plans, guards


# v2's replaceable planning code: the order in which one case's reviewed repairs are tried. The default keeps the
# router's order. It cannot add, drop or repeat a plan, or separate a pair that the reviewed plans link.
PLANNING_POLICY = (Path(__file__).parent / "policies/planning.py").read_text(encoding="utf-8")


def planning_rows(plans, items, base):
    by_id = {item["id"]: item for item in items}
    index = {step["id"]: number for number, step in enumerate(base["steps"])}
    # A plan or a temporary freeze that names another finding depends on it; the reviewed order of that pair stays.
    text = {key: json.dumps([by_id[key].get("repair_plan"), plans[key].get("preserve", [])], ensure_ascii=False)
            for key in plans}

    def linked(a, b):
        return any(re.search(rf"\b{re.escape(other)}\b", text[key]) for key, other in ((a, b), (b, a)))

    rows = []
    for key, route in plans.items():
        item = by_id[key]
        found = item.get("step")
        need = item.get("need")
        rows.append({"id": key, "need": need if isinstance(need, str) and need in NEEDS else "unknown",
                     "finding_step_index": index.get(found) if isinstance(found, str) else None,
                     "edit_step_index": index.get(repair_step_id(item)),
                     "may_add_step": bool(route.get("new_component_role")),
                     "instruction_only": bool(route.get("reviewed_plan", {}).get("instruction_only")),
                     "preserved_paths": len(route.get("preserve", [])),
                     "after": [row["id"] for row in rows if linked(row["id"], key)]})
    return rows


async def planning_order(source, offered):
    order = await run_policy(source, offered)
    if (not isinstance(order, list) or not all(isinstance(key, str) for key in order)
            or sorted(order) != sorted(row["id"] for row in offered)):
        raise CodeStepError("planning code must return every offered plan id exactly once")
    if any(order.index(first) > order.index(row["id"]) for row in offered for first in row["after"]):
        raise CodeStepError("planning code must keep each plan behind the plans listed in its after field")
    return order


async def stage_repair(call, spec, case, base, baseline_run, run_pipeline, history, result, plans, guards, experience=(),
                       *, regression_checks=(), planning_policy=None):
    """Apply the queued repairs one item at a time; each must pass its probe and audit to stay."""
    items = result["items"]
    by_id = {item["id"]: item for item in items}
    if planning_policy is not None and len(plans) > 1:
        # Everything this repair starts from besides the order. Two arms decided on the same input only if it is equal.
        context = hashlib.sha256(json.dumps(
            [spec, case, base, baseline_run, history, result, plans, guards, list(experience), list(regression_checks)],
            ensure_ascii=False, sort_keys=True, default=repr).encode()).hexdigest()
        record = result["planning_policy"] = {"offered": planning_rows(plans, items, base), "chosen": list(plans),
                                              "context": context}
        try:
            record["chosen"] = await planning_order(planning_policy, record["offered"])
        except CodeStepError as error:
            # The reviewed order stands, and the failure counts against this planning code.
            record["error"] = str(error)
        plans = {key: plans[key] for key in record["chosen"]}
    ordered = [by_id[key] for key in plans]
    first_route = next(iter(plans.values()))
    result.update(route="change", experiment={**first_route, "ids": list(plans)})
    result["diagnostic_guards"] = []

    async def verify_step(item, trial):
        guard_ids = [*result["verified_ids"], item["id"]]
        tested = []
        for key in guard_ids:
            config = guards.get(key)
            if config is None or config in tested:
                continue
            await verify_diagnostic_candidate(call, config, case, baseline_run, trial)
            if trial["candidate"] is None:
                return
            tested.append(config)
        if item["id"] in guards:
            result["diagnostic_guards"].append({"item_id": item["id"], "config": guards[item["id"]]})

    await change_candidate(call, spec, case, base, baseline_run, first_route, ordered, result, run_pipeline, history,
                           item_routes=plans, verify_step=verify_step if guards else None,
                           **({"experience": experience} if experience else {}),
                           **({"regression_checks": regression_checks} if regression_checks else {}))


async def prepare_route(call, spec, case, base, baseline_run, run_pipeline, route, result, actionable):
    items = result["items"]
    selected = single_experiment(route, items)
    config = spec.get("frozen_diagnostic")
    pending = []
    match = None
    if route["route"] == "diagnostic":
        if len(selected) != 1 or selected[0]["validity"]["status"] != "confirmed":
            raise ValueError("A frozen diagnostic needs exactly one confirmed item")
        config = diagnostic_for(spec, selected[0], route.get("criterion_id"))
        if config is None:
            raise ValueError("No applicable diagnostic criterion for this item")
        pending = selected
        match = {"item_id": selected[0]["id"], "reason": route["reason"]}
    elif config and route["route"] == "change":
        # Ask whether the intended change addresses the configured diagnostic, not merely the same step.
        pending = [i for i in selected if config["repair_step"] in (i["step"], repair_step_id(i))]
    elif config and route["route"] in ("observe", "defer"):
        pending = [i for i in items if config["repair_step"] in (i["step"], repair_step_id(i)) and i["validity"]["status"] == "confirmed"
                   and i["feasibility"]["status"] != "possible"]

    checked_config = None
    if pending:
        diagnostic = await diagnose_frozen_hold(call, spec, case, base, baseline_run, {"items": pending},
                                                config=config, match=match)
        if "diagnostic_match" in diagnostic:
            result["diagnostic_match"] = diagnostic["diagnostic_match"]
        if diagnostic.get("incomplete") or diagnostic["route"] == "diagnostic" or match is not None:
            result.update({k: v for k, v in diagnostic.items() if k != "items"})
            if route["route"] != "change":
                trial_route = await diagnostic_repair_plan(call, spec, case, base, result)
                if trial_route:
                    return trial_route, [next(i for i in items if i["id"] == trial_route["ids"][0])], config
                return
            if result["diagnostic_decision"] != "test_repair":
                return
            # Keep R6's entire, already-feasible edit contract, selected IDs and protected paths.
            checked_config = config
            route = {**route, "diagnostic_evidence": result["frozen_diagnostic"]}
    if (not config and route["route"] == "keep" and route.get("deferred_reasons")
            and (actionable or readiness(baseline_run["grade"]) != "ready")):
        # Older router responses used keep for both clean cases and deferred repairs.
        route = {**route, "route": "defer", "ids": []}
        selected = []
    result.update(route=route["route"], reason=route["reason"], experiment=route)
    deferred = route.get("deferred_reasons", {})
    if not isinstance(deferred, dict):
        raise ValueError("deferred_reasons must map checklist IDs to reasons")
    selected_ids = {item["id"] for item in selected}
    for item in items:
        if item["validity"]["status"] == "confirmed" and item["feasibility"]["status"] == "possible":
            if item["id"] in selected_ids:
                item["reason"] = f"{route['route']} experiment: {route['reason']}"
            else:
                reason = deferred.get(item["id"])
                if not isinstance(reason, str) or not reason.strip():
                    if item.get("plan_review", {}).get("status") == "aligned":
                        reason = "Reviewed separately after the primary experiment."
                    else:
                        reason = "Not selected; R6 supplied no item-specific reason"
                        result.setdefault("diagnostic_gaps", []).append({"id": item["id"], "reason": reason})
                item["reason"] = reason
    if route["route"] == "change":
        # A new experiment must authorize its edit surface before R7 sees it.
        # Older stored experiments can still be inspected/replayed independently.
        for key in ("expected_behavior", "risk"):
            required_text(route, key)
        if "component_roles" not in route or "preserve" not in route:
            raise ValueError("Change requires explicit component roles and preservation checks")
        return route, selected, checked_config
    elif route["route"] == "observe":
        replay = await run_pipeline(base, case["input"])
        result["observation"] = {"trace": replay["trace"], "output": replay["output"],
                                 "output_changed": replay["output"] != baseline_run["output"]}
    elif route["route"] == "evaluator":
        report = await evaluator_audit(call, spec, case, baseline_run)
        result["evaluator_audit"] = report
        if report["status"] == "error":
            result.update(incomplete=True, reason=report["reason"])
    elif route["route"] == "rubric_gap":
        if spec["metric"] == "exact":
            raise ValueError("A fixed exact-match metric has no model-defined rubric to amend")
        result["rubric_question"] = route["rubric_question"]
    elif route["route"] == "restructure":
        if structure_locked(spec):
            result.update(reason="A restructure was requested, but the pipeline structure is locked.",
                          structure_locked=True)
        else:
            # The whole-pipeline candidate is designed once per round from every case's request.
            result["restructure_request"] = restructure_request(route)


async def diagnose_frozen_hold(call, spec, case, base, baseline_run, previous_case, *, config=None, match=None):
    """Investigate a confirmed symptom on the saved output without authorizing a patch."""
    # Hold continuations must use the project's configured, dependency-checked experiment.
    if config is None:
        config = spec["frozen_diagnostic"]
    # A historical checklist may also include attempted edits and audits. Start a fresh experiment.
    items = [{k: deepcopy(v) for k, v in item.items()
              if k in ("id", "step", "claim", "evidence", "alternative", "need", "runtime_excerpt",
                       "validity", "feasibility", "repair_plan", "plan_review")}
             for item in previous_case.get("items", [])]
    for item in items:
        item.update(status="deferred", repair_attempted=False)
    row = {"case_id": case["id"], "items": items, "route": "defer", "candidate": None,
           "repair_attempted": False, "repair_outcome": "unattempted",
           "diagnostic_decision": "inconclusive", "reason": "No matching confirmed item."}
    matches = {i["id"]: i for i in items if config["repair_step"] in (i["step"], repair_step_id(i))
               and i["validity"]["status"] == "confirmed"}
    if not matches or config["repair_step"] not in {s["id"] for s in base["steps"]}:
        return row
    needed = diagnostic_min_calls(config)
    remaining = getattr(call, "remaining", None)
    if match is None:
        if isinstance(remaining, int) and remaining < 1:
            return {**row, "reason": "Insufficient budget to match the frozen diagnostic.", "incomplete": True}
        match = await call("R6", {"mode": "match_frozen_diagnostic", "description": config["description"],
                                  "items": [{k: i[k] for k in ("id", "claim", "evidence")} for i in matches.values()]})
        if isinstance(remaining, int):
            remaining -= 1
    reason = required_text(match, "reason")
    if "item_id" not in match:
        raise ValueError("Diagnostic matching requires an item_id or null")
    key = match["item_id"]
    row["diagnostic_match"] = {"item_id": key, "reason": reason, "diagnostic_id": config["id"]}
    if key is None:
        return {**row, "reason": reason}
    if not isinstance(key, str) or key not in matches:
        raise ValueError("Diagnostic matched an unconfirmed or unrelated component")
    if isinstance(remaining, int) and remaining < needed:
        return {**row, "reason": "Insufficient budget for the frozen diagnostic.", "incomplete": True}
    probe = await run_frozen_diagnostic(call, config, baseline_run["output"], case_input=case["input"], run=baseline_run)
    decision = {"supported": "test_repair", "not_supported": "retain", "inconclusive": "inconclusive"}[probe["status"]]
    return {**row, "route": "diagnostic", "diagnostic_config": config, "frozen_diagnostic": probe,
            "diagnostic_decision": decision, "incomplete": decision == "inconclusive" or bool(probe.get("incomplete")),
            "experiment": {"route": "diagnostic", "ids": [key], "reason": reason, "diagnostic_id": config["id"]},
            "reason": probe["reason"]}


async def verify_diagnostic_candidate(call, config, case, baseline_run, result):
    """Retain the candidate only if the intervention is valid and its frozen recheck clears the defect."""
    if result["candidate"] is None:
        return
    output = result["probe"]["output"]
    check = check_intervention(config, baseline_run["output"], output)
    result["intervention_check"] = check
    if not check["passed"]:
        result.update(candidate=None, reason=check["reason"])
        return
    remaining = getattr(call, "remaining", None)
    if isinstance(remaining, int) and remaining < diagnostic_min_calls(config):
        probe = {"status": "inconclusive", "incomplete": True, "reason": "Insufficient budget for the candidate recheck."}
    else:
        try:
            probe = await run_frozen_diagnostic(call, config, output, case_input=case["input"])
        except Exception as error:
            probe = {"status": "inconclusive", "incomplete": True, "reason": f"Candidate recheck incomplete: {error}"}
    result["candidate_diagnostic"] = probe
    if probe["status"] == "inconclusive":
        result.update(candidate=None, incomplete=True, diagnostic_decision="candidate_unverified", reason=probe["reason"])
    elif probe["status"] != "not_supported":
        result.update(candidate=None, reason="The candidate still exhibits the diagnosed defect: " + probe["reason"])


async def diagnostic_repair_plan(call, spec, case, base, result):
    """A supported diagnostic justifies a small test. R5 checks its runtime prerequisites."""
    if result.get("diagnostic_decision") != "test_repair":
        return
    config = result.get("diagnostic_config") or spec["frozen_diagnostic"]
    key, = result["experiment"]["ids"]
    item = next(i for i in result["items"] if i["id"] == key)
    if item.get("plan_review", {}).get("status") != "aligned" or item["repair_plan"].get("duplicate_of"):
        result.update(diagnostic_decision="defer_repair", reason="The repair requires an independently aligned plan.")
        return
    payload = {"mode": "trial_feasibility", "input": case["input"], "pipeline": base,
               "repair_step": repair_step_id(item), "experiment": item["repair_plan"]["action"],
               "diagnostic_constraint": config["repair_hint"],
               "observed": result["frozen_diagnostic"], "inspect_prerequisites": True,
               "allowed_operation_ids": sorted(OPS)}
    feasible = await verdict(call, "R5", payload, {"possible", "impossible", "unknown"}, operational_prerequisites)
    result["trial_feasibility"] = feasible
    if feasible["status"] != "possible":
        result.update(diagnostic_decision="defer_repair", reason=feasible["reason"])
        if feasible.get("incomplete"):
            result["incomplete"] = True
        return
    route = {**result["experiment"], "route": "change", "hypothesis": config["repair_hint"],
             "expected_behavior": config["repair_hint"], "falsifier": "The frozen evidence still supports the diagnosed defect after the edit.",
             "component_roles": {repair_step_id(item): config["repair_hint"]}, "preserve": [],
             "risk": "The change may break other requirements or previously successful cases.",
             "diagnostic_evidence": result["frozen_diagnostic"], "trial_feasibility": feasible}
    result.update(route="change", experiment=route)
    return route


def finish_repair_record(result, actionable):
    result["repair_attempted"] = any(item["repair_attempted"] for item in result["items"])
    if result["candidate"] is not None:
        outcome = "candidate"
    elif result.get("diagnostic_decision") == "candidate_unverified":
        outcome = "unverified_candidate"
    elif result["repair_attempted"]:
        outcome = "attempted_no_candidate"
    elif (actionable or result["route"] == "defer" or result.get("incomplete")
          or result.get("diagnostic_decision") in ("test_repair", "defer_repair")):
        outcome = "unattempted"
    else:
        outcome = "not_applicable"
    result["repair_outcome"] = outcome


def new_case_result(case):
    return {"case_id": case["id"], "candidate": None, "items": [], "route": "incomplete", "reason": ""}


def actionable_items(result, ids):
    return [item for item in result["items"] if item["id"] in set(ids)]


async def stage_diagnose(call, spec, case, base, baseline_run, history, remaining, result, *,
                         case_facts=None, fact_extraction_error=None, experience=(), experience_limit=6,
                         step_rewards=None, regression_checks=()):
    """Find and verify this case's defects. Returns (router payload, IDs that are confirmed and feasible)."""
    features = spec.get("research_features", {})
    coverage = []
    items, gaps = await diagnose(call, spec, case, base, baseline_run, history, coverage=coverage,
                                 case_facts=case_facts, regression_checks=regression_checks)
    if features.get("finesure") and fact_extraction_error:
        gaps.append({"lens": "required fact coverage", "reason": fact_extraction_error})
    result.update(items=items, diagnostic_gaps=gaps)
    if features.get("finesure"):
        result["fact_coverage"] = coverage
    visible_literals = json.dumps([case["input"], baseline_run["output"], baseline_run["trace"]],
                                  ensure_ascii=False)
    await asyncio.gather(*(verify_item(call, spec, case, base, baseline_run, item, visible_literals)
                           for item in items))
    actionable = [i for i in items if i["validity"]["status"] == "confirmed"
                  and i["feasibility"]["status"] == "possible"]
    routing = {
        "checklist": items, "diagnostic_gaps": gaps, "history": history,
        "remaining_calls": getattr(call, "remaining", remaining),
        "spec": spec, "pipeline": base, "baseline_grade": baseline_run.get("grade"),
        "case_id": case["id"], "baseline_output": baseline_run["output"],
    }
    if features.get("textgrad"):
        confirmed = [item for item in items if item["validity"]["status"] == "confirmed"]
        feedback = []
        try:
            feedback = await upstream_feedback(call, base, baseline_run, confirmed, remaining)
        except Exception as error:  # noqa: BLE001 - optional model feedback must not stop routing.
            gaps.append({"lens": "upstream diagnosis", "reason": str(error)})
        result["upstream_feedback"] = routing["upstream_feedback"] = feedback
        routing["remaining_calls"] = getattr(call, "remaining", remaining)
    project_probe = spec.get("frozen_diagnostic")
    if project_probe:
        routing["available_diagnostic"] = {k: project_probe[k] for k in ("id", "description", "repair_step")}
    steps = {s["id"] for s in base["steps"]}
    if project_probe:
        steps.discard(project_probe["repair_step"])
    if (spec.get("metric") == "semantic" and spec.get("guide")
            and any(i["validity"]["status"] == "confirmed" and i["step"] in steps for i in items)):
        criteria = [r["id"] for r in diagnostic_rules(spec)]
        if criteria or not spec.get("scoring_sheet"):
            review = {"kind": "evidence_review", "criteria": criteria}
            if project_probe:
                routing["available_diagnostic"]["other_steps"] = review
            else:
                routing["available_diagnostic"] = review
    if step_rewards:
        routing["step_rewards"] = step_rewards
    lessons = select_lessons(experience, {item.get("need") for item in items}, experience_limit)
    if lessons:
        routing["experience"] = lessons
    return routing, [item["id"] for item in actionable]


def note_gaps(result):
    """A diagnosis with open gaps or unfinished verdicts leaves the case incomplete even if a repair passed."""
    items = result["items"]
    if result.get("diagnostic_gaps") or any(item[field].get("incomplete") for item in items
                                           for field in ("validity", "feasibility")):
        result["incomplete"] = True


def case_failure(result, error):
    """Keep every disposition already recorded when a later call fails."""
    result.update(candidate=None, incomplete=True, reason=f"Case experiment incomplete: {error}")
    if result.get("repair_stage") == "probe":
        result["probe_error"] = {"type": type(error).__name__, "reason": str(error)}
        if isinstance(error, PipelineExecutionError):
            result["probe_error"].update(step=error.step_id, trace=error.trace)
    for item in result["items"]:
        item.setdefault("status", "deferred")
        item.setdefault("reason", result["reason"])


async def stage_finish(call, spec, case, baseline_run, result, actionable, *, case_facts=None, remaining=None):
    for item in result["items"]:
        review = item.get("plan_review", {})
        if review and not item["repair_attempted"]:
            if review["status"] != "aligned":
                item["reason"] = f"Plan review {review['status']}: {review['reason']}"
            elif item["repair_plan"].get("duplicate_of"):
                item["reason"] = f"Duplicate plan; representative is {item['repair_plan']['duplicate_of']}"
    if spec.get("research_features", {}).get("finesure") and result["route"] == "change":
        result["post_repair_fact_coverage"] = await recheck_fact_coverage(
            call, diagnostic_facts(spec, case_facts), case["input"], result["fact_coverage"],
            baseline_run["output"], result.get("probe", {}), remaining)
    finish_repair_record(result, actionable)
    return result


async def explore(call, spec, case, base, baseline_run, history, remaining, run_pipeline, *,
                  case_facts=None, fact_extraction_error=None, experience=(), experience_limit=6, step_rewards=None):
    """Return a case result, retaining all known dispositions even if a later call fails."""
    from .case_graph import build_case_graph
    graph = build_case_graph(call, run_pipeline, experience_limit)
    state = await graph.ainvoke({
        "spec": spec, "case": case, "base": base, "baseline_run": baseline_run, "history": history,
        "remaining": remaining, "case_facts": case_facts, "fact_extraction_error": fact_extraction_error,
        "experience": list(experience), "step_rewards": step_rewards, "result": new_case_result(case)})
    return state["result"]
