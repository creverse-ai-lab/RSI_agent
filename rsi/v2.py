"""RSI v2: bounded phases of the v1 optimizer, with at most one verified change to its own code between phases.

Layer 1 is the v1 graph run on the development cases only. Layer 2 reads what every development round decided,
asks once for one exact edit to one policy module (composition, planning or selection). The installed sources in
rsi/policies are never written: the edit applies to this run's own copy, kept with its version in the checkpoint. The
edited copy must pass the static check and local contract inputs, then the recorded decisions are replayed with it. If
a cited decision changes, the code in force and the proposal each run Layer 1 on independent
tasks, from one shared state just before the module decides and with equal remaining requests. The module is replaced
only when the held-back cases of those tasks improve, both arms answered the same input differently, and none
regresses, or when repeated comparisons show equal quality at a lower cost. The comparison never starts another
Layer 2. A run may name earlier runs of other tasks (rsi.policy_memory); their verified edits are tried on the current
decisions and can be proposed again, but pass every check here like a new edit. The proposed code runs only in the
code-step sandbox; grading, weights, audits, protected paths, budgets, benchmark data and this promotion rule are
outside what it can reach. The final cases of the task being optimized are evaluated once, after the last phase, by the
unchanged v1 final stages.
"""
import ast
import difflib
import hashlib
import io
import re
import tempfile
from collections import Counter
from copy import deepcopy
from functools import partial
from itertools import combinations, islice
from pathlib import Path

from .case_graph import shared_plans
from .cases import PLANNING_POLICY, note_gaps, planning_order
from .composition import AUDITS, COMPOSITION_POLICY, audit_plan, composition_choice
from .fewshot import check_held_out_examples, held_elsewhere, lost_runs
from .model import request_reserve
from .optimization_layers import (_shares_data, check_role_validation, configure_run_roles, layer_enabled, resolve_layers,
                                  role_validation)
from .profile_guard import watched_examples
from .reliability import check_weights, is_ready, run_score
from .role_search import role_case_identities, role_case_objects, validate_role_search
from .sandbox import CodeStepError, check_source
from .session import run_to_review
from .store import Store
from .trial import final_evaluation_cost, traced_runs
from .v2_cost import _actual_usage, _meta_usage, _spent, cost_saving
from .workflow import (DEFAULT_PATIENCE, DEFAULT_POLICY, QUALITY_SIGNALS, baseline_pipeline, build_graph, comparison, digest,
                       evaluate, metrics, pair_checks, policy_choice, round_reserve, validate_manifest)

MAX_PHASES = 3
MAX_PHASE_ROUNDS = 5
# Extra repetitions of the whole comparison that a claim of equal quality at lower cost may spend. One repetition
# cannot show how much the request count varies by itself.
COST_REPEATS = (0, 2, 3)
# A phase that ended for one of these reasons left work a different policy could still do.
CONTINUE = ("no_improvement", "round_limit")
# The replaceable modules, each in rsi/policies/<name>.py: the starting code, and the check every answer passes where it is used and on replay.
MODULES = {"composition": (COMPOSITION_POLICY, composition_choice), "planning": (PLANNING_POLICY, planning_order),
           "selection": (DEFAULT_POLICY, policy_choice)}
# Where the two arms of a comparison part: the stage of the first round in which the module decides. Planning decides
# inside the parallel case runs, so its arms part before the round; the findings and plans of that round are made once
# for both (rsi.case_graph.shared_plans) and their inputs are matched afterwards.
FORKS = {"composition": "compose", "planning": "swarm", "selection": "select"}
# Comparison results that let the remaining tasks run. "unverified" means that no changed decision was tested.
EXERCISED = ("improved", "tie")
PASSING = (*EXERCISED, "unverified")
MAX_INCIDENTS = 12  # per module, in one proposal request
MAX_ALTERNATIVES = 3  # composition answers listed per incident
MAX_TRANSFERS = 3  # earlier results shown per module, in one proposal request
# What the proposal request may show of a decision.
INCIDENT_FIELDS = ("id", "offered", "chosen", "alternatives", "outcome", "policy_failed")
REASONS = ("hypothesis", "expected_effect", "regression_risk", "falsifier")
PROPOSAL_FIELDS = {"module", "base_version", "base_sha256", "before", "after", "incidents", *REASONS}
REUSE_FIELDS = PROPOSAL_FIELDS - {"before", "after"} | {"reuse_id"}


def _repairs(*rows, carried=()):
    """Composition input from (round, case, gain, candidate, positions it conflicts with)."""
    ids = [("p1" if i in carried else "") + f"r{row[0]}c{row[1]}" for i, row in enumerate(rows)]
    return [{"id": ids[n], "round": number, "gain": gain, "candidate": candidate, "regressed_cases": n % 2,
             "changed_steps": 1 + n % 3, "conflicts_with": [ids[other] for other in conflicts]}
            for n, (number, _, gain, candidate, conflicts) in enumerate(rows)]


def _plans(*rows):
    """Planning input from (item number, finding step, edited step, item numbers that must stay ahead)."""
    return [{"id": f"i{item}", "need": ("format", "unknown", "wiring")[n % 3], "finding_step_index": found,
             "edit_step_index": edited, "may_add_step": edited is None, "instruction_only": n % 2 == 1,
             "preserved_paths": n % 4, "after": [f"i{other}" for other in after]}
            for n, (item, found, edited, after) in enumerate(rows)]


def _candidates(*rows):
    """Selection input from (score gain, readiness gain, resolved violations, criteria gain, task calls)."""
    signals = ("score", "readiness", "violations", "criteria")
    return sorted(({"id": digest([len(rows), n]), "mean_gain": row[0], "readiness_gain": row[1],
                    "resolved_violations": row[2], "criteria_gain": row[3], "task_calls": row[4],
                    "improvements": [name for name, gain in zip(signals, row) if gain > 0] or ["fewer_calls"],
                    "improved_cases": int(row[0] > 0), "pipeline_chars": 300 + 70 * (n % 4)}
                   for n, row in enumerate(rows)), key=lambda row: row["id"])


# Valid inputs that no task produced. They vary ids, sizes, ties, conflicts and dependencies. Passing them shows that
# the code keeps its contract here, not that it decides well or is deterministic everywhere.
CONTRACT_INPUTS = {
    "composition": [
        _repairs((2, 7, 0.25, 1, ()), (3, 4, 1, 2, ())),
        _repairs((1, 5, 1, 1, ()), (1, 8, 1, 2, ()), (1, 1, 1, 3, ()), carried=(2,)),
        _repairs((1, 12, 0.5, 1, (1,)), (4, 3, 0.5, 2, (0,))),
        _repairs((2, 5, 0, 1, (2,)), (2, 9, 0.1, 1, ()), (3, 5, 1, 2, (0, 3)), (3, 6, 0.1, 3, (2,)), (5, 11, 0.1, 4, ())),
        _repairs(*((1 + n // 6, 1 + n % 6, n % 5 / 4, n + 1, [m for m in (n - 1, n + 1) if 0 <= m < 24]) for n in range(24)))],
    "planning": [
        _plans((4, 1, 0, ()), (9, None, 2, ())),
        _plans((8, 3, 3, ()), (3, 0, 3, (8,))),
        _plans((2, 0, 1, ()), (5, 1, None, (2,)), (11, 1, 1, (2, 5))),
        _plans(*((20 - n, n % 4, (n * 3) % 5, (20 - n + 2,) if n % 3 == 2 else ()) for n in range(12)))],
    "selection": [
        _candidates((0.5, 0, 0, 0, 4), (0.25, 1, 1, 1, 2)),
        _candidates(*[(0, 1, 0, 0, 3)] * 3),
        _candidates((0, 0, 0, 0, 1), (0, 0, 2, 1, 6), (0, 0, 0, 1, 6)),
        _candidates(*((n % 4 / 4, n % 3, n % 2, n % 5, 1 + n % 6) for n in range(16)))]}


def fingerprint(project, case_ids=False):
    """What identifies a task, as digests: its name and the inputs and source IDs of every split.

    With `case_ids`, also the IDs of the cases without a source_id, which an explicit source_id elsewhere may name.
    """
    cases = [case for split in ("design", "dev", "final", "frozen_controls", "design_validation")
             for case in project.get(split, [])]
    # Role calibration payloads reach the optimizer roles too. Without them the fingerprint is as before.
    probes = role_case_identities(project.get("rsi_model_search"))
    found = {"project": digest(project["project"]),
             "inputs": sorted({digest(case["input"]) for case in cases} | {digest(v) for k, v in probes if k == "input"}),
             "source_ids": sorted({digest(case["source_id"]) for case in cases if "source_id" in case}
                                  | {digest(v) for k, v in probes if k == "source_id"})}
    if case_ids:
        found["case_ids"] = sorted({digest(case["id"]) for case in cases if "source_id" not in case})
    return found


def overlaps(one, other):
    """The same name, input or source_id, or a source_id of one that names a case of the other. Two case IDs alone are
    local names, such as dev-0 in two unrelated projects."""
    return (one["project"] == other["project"] or any(set(one[key]) & set(other[key]) for key in ("inputs", "source_ids"))
            or bool(set(one["source_ids"]) & set(other.get("case_ids", [])))
            or bool(set(other["source_ids"]) & set(one.get("case_ids", []))))


def calibration(project):
    """Digests of what the role calibration of a task sends and no case of it holds as input, source_id or ID."""
    raw, cases = project.get("rsi_model_search"), fingerprint({**project, "rsi_model_search": None}, True)
    return ({digest(value) for _, value in role_case_identities(raw)} | {digest(value) for value in role_case_objects(raw)}
            ) - {key for field in ("inputs", "source_ids", "case_ids") for key in cases[field]}


def uncalibrated(known):
    """`known` as runs recorded it before their target carried its calibration; inherited ones are kept as received."""
    return {**known, "target": {key: value for key, value in known["target"].items() if key != "calibration"}}


def legacy_provenance(known):
    """`known` as runs recorded it before their own fingerprints kept case IDs; inherited ones are kept as received."""
    def old(task):
        return {key: value for key, value in task.items() if key != "case_ids"}
    known = uncalibrated(known)
    return {**known, "target": old(known["target"]), "meta": [old(task) for task in known["meta"]],
            **({"role_validation": old(known["role_validation"])} if "role_validation" in known else {})}


def as_recorded(started, known):
    """`known` in the form a run recorded its provenance in (`started`)."""
    if "case_ids" not in started["target"]:
        return legacy_provenance(known)
    return known if "calibration" in started["target"] else uncalibrated(known)


def shown(pipeline, project):
    """Digests of the inputs that a pipeline of `project` shows as worked examples and that are no input of the project.
    Its own design inputs are in its fingerprint already."""
    return ({digest(row["sources"]["input"]) for step in (pipeline or {}).get("steps", [])
             for row in step.get("examples", []) if "input" in row["sources"]} - set(fingerprint(project)["inputs"]))


def sent(*projects):
    """Digests of the objects and arrays that role calibration payloads send whole, and of the other inputs that a
    supplied pipeline shows (shown). Kept out of the fingerprint, so a project without either has none."""
    return sorted({digest(value) for project in projects for value in role_case_objects(project.get("rsi_model_search"))}
                  .union(*(shown(project.get("pipeline"), project) for project in projects)))


def provenance(manifest, tasks, memory=None):
    """The tasks that the module changes of a run can depend on, including those behind the edits it was offered.

    The project on which Optimas chose the roles is marked: it shaped the run but is no evidence for a change.
    """
    def identity(project):
        """A benchmark or role validation project is not stored with the run, so the inputs its pipeline shows are
        kept here. The target's are read from its manifest (sent). Without any the record is as before."""
        found = sorted(shown(project.get("pipeline"), project))
        return {**fingerprint(project, True), **({"sent": found} if found else {})}

    # The target's calibration goes on with it, so that a run that inherits this one can still tell it from a case.
    found = sorted(calibration(manifest))
    own = {"target": {**fingerprint(manifest, True), **({"calibration": found} if found else {})},
           "meta": [identity(task) for task in tasks], "inherited": []}
    manifest = resolve_layers(manifest)
    if layer_enabled(manifest, "optimas"):
        own["role_validation"] = {**identity(manifest["optimization_layers"]["optimas"]["validation_project"]),
                                  "roles_only": True}
    if memory:
        # A caller of run_v2 may preload evidence and then change the tasks before starting the graph.
        if memory.get("for_tasks") != digest([own, sent(manifest, *tasks)]):
            raise ValueError("Policy memory must match the tasks it was started with")
        own["inherited"] = memory["tasks"]
    return own


def validate_v2(manifest, tasks, phases, rounds, cost_repeats=0, patience=DEFAULT_PATIENCE):
    if type(patience) is not int or patience < 1:
        raise ValueError("patience must be a positive number of rounds")
    if type(phases) is not int or not 1 <= phases <= MAX_PHASES:
        raise ValueError(f"phases must be between 1 and {MAX_PHASES}")
    if type(rounds) is not int or not 1 <= rounds <= MAX_PHASE_ROUNDS:
        raise ValueError(f"rounds per phase must be between 1 and {MAX_PHASE_ROUNDS}")
    if type(cost_repeats) is not int or cost_repeats not in COST_REPEATS:
        raise ValueError(f"cost repeats must be one of {COST_REPEATS}")

    manifest, tasks = resolve_layers(manifest), [resolve_layers(task) for task in tasks]
    for data in (manifest, *tasks):
        validate_manifest(data)
        if data.get("weights") is not None and data.get("metric") == "exact":
            raise ValueError("weights weigh the semantic scoring sheet; an exact metric grades by the reference output")
        if data.get("weights") is not None and data.get("metric", "semantic") == "semantic":
            if not isinstance(data["weights"], dict):
                raise ValueError("weights must map scoring sheet IDs to numbers")
            # Which IDs the sheet has is known only once it is built; their values can be checked now.
            check_weights([{"id": key, "weight": value} for key, value in data["weights"].items()],
                          [{"id": key} for key in data["weights"]])
    check_role_validation(manifest)
    known = [manifest]
    if layer_enabled(manifest, "optimas"):
        # The roles that work on every task are chosen on this project.
        known.append(manifest["optimization_layers"]["optimas"]["validation_project"])
    for task in tasks:
        if task.get("pipeline") is None:
            raise ValueError("A benchmark task needs its own starting pipeline")
        baseline_pipeline(task, None)
        if "joint_search" in task or "rsi_model_search" in task:
            raise ValueError("Benchmark tasks cannot run a model search of their own")
        if "spec_from" in task:
            raise ValueError("Benchmark tasks must derive their own evaluation criteria")
        identity = fingerprint(task, True)
        if any(overlaps(identity, fingerprint(other, True)) or _shares_data(task, other) for other in known):
            raise ValueError("Benchmark tasks must be independent of the optimized task, its role validation and each other")
        known.append(task)
    # A supplied pipeline shows its examples to the roles and the TASK steps of every run of its project.
    for project in known:
        check_held_out_examples(project.get("pipeline"), *(other for other in known if other is not project))


def _sources(policies):
    return {name: row["source"] for name, row in policies.items()}


def _merge_inputs(rounds, number, sources, carried=None):
    """The pipelines that one recorded composition merged: (current, repairs by offered id, pipelines already compared)."""
    cases = {f"{rd['round']}/{case['case_id']}": (rd["round"], case) for rd in rounds for case in rd["cases"]}
    repairs, current = {}, None
    for row_id, key in sources.items():
        if carried and key in carried:
            repairs[row_id] = carried[key]
            continue
        found, case = cases[key]
        origin = case["repair_origin"]
        repairs[row_id] = {"parent": origin["parent"], "candidate": case["candidate"], "candidate_id": origin["candidate_id"]}
        if found == number:
            current = origin["parent"]
    return current, repairs, {row["repair_origin"]["candidate_id"] for found, row in cases.values()
                              if found == number and row.get("repair_origin")}


def _decision(module, record, chosen):
    """What a choice leads to. A composition choice counts only for the merge it sends to an audit, and for how."""
    if module != "composition":
        return chosen
    current, repairs, compared = record["merge"]
    keys, _, blocked = audit_plan(current, repairs, chosen["repairs"], compared, digest)
    return {"repairs": [], "audit": None} if blocked else {"repairs": sorted(keys), "audit": chosen["audit"]}


def _alternatives(module, record):
    """Other decisions the same input allowed. Without one, the recorded decision says nothing about the code."""
    offered, chosen = record["offered"], record["chosen"]
    if module == "selection":
        return [row["id"] for row in offered if row["id"] != chosen]
    if module == "planning":
        after = {row["id"]: row["after"] for row in offered}
        return [[*chosen[:i], second, first, *chosen[i + 2:]]
                for i, (first, second) in enumerate(zip(chosen, chosen[1:])) if first not in after[second]]
    seen = [_decision(module, record, chosen)]

    def audited(orders, audit):
        for order in orders:
            choice = {"repairs": order, "audit": audit}
            result = _decision(module, record, choice)
            if result["repairs"] and result not in seen:
                seen.append(result)
                yield choice

    ids = [*chosen["repairs"], *(row["id"] for row in offered if row["id"] not in chosen["repairs"])]
    other = next(audit for audit in AUDITS if audit != chosen["audit"])
    # A repair that was left out gets its chance by going first.
    leads = [[key, *(k for k in ids if k != key)] for key in ids if key not in seen[0]["repairs"]]
    found = [*audited([chosen["repairs"]], other), *islice(audited(leads, chosen["audit"]), MAX_ALTERNATIVES - 1)]
    return found or list(islice(audited(map(list, combinations(ids, 2)), chosen["audit"]), MAX_ALTERNATIVES))


def decisions(phase, rounds):
    """Every recorded policy decision of a phase with what followed it, by module.

    Only code-derived values describe a decision: no case text, model commentary, case ID or step ID. The exception is
    `merge`, the pipelines a composition is replayed with; it and `parent`, the digest of the round's starting
    pipeline, stay in this module (see INCIDENT_FIELDS). A failure that came from a lost request or an unsettled
    grade is marked uncertain, so no change can be argued from it.
    """
    found = {name: [] for name in MODULES}

    def add(module, where, record, outcome, uncertain=False, **extra):
        record = {**record, **extra}
        found[module].append({
            "id": f"phase{phase}.{where}.{module}", "parent": rd.get("exploration_baseline"),
            "offered": record["offered"], "chosen": record["chosen"],
            "alternatives": _alternatives(module, record), "outcome": outcome, "uncertain": bool(uncertain),
            **({"policy_failed": True} if "error" in record else {}), **extra})

    for rd in rounds:
        number = rd["round"]
        for index, case in enumerate(rd["cases"], 1):
            if "planning_policy" not in case:
                continue
            steps = case.get("repair_steps", [])
            rows = []
            for step in steps:
                failure = step.get("failure", {})
                writer = failure.get("previous_writer", {}).get("item_id")
                rows.append({"id": step["id"], "outcome": step["outcome"], "stage": step.get("stage"),
                             **({"conflicts_with_earlier": writer} if writer else {})})
            add("planning", f"r{number}c{index}", case["planning_policy"],
                {"repairs": rows, "candidate": case.get("candidate") is not None},
                any(step.get("incomplete") for step in steps),
                **{key: case["planning_policy"][key] for key in ("context",) if key in case["planning_policy"]})
        report = rd.get("composition") or {}
        if "policy" in report:
            audits = report.get("audits", {})
            names = {key: name for name, key in report["policy"]["sources"].items()}
            add("composition", f"r{number}", report["policy"], {
                "status": report["status"], "merged": [names[key] for key in report.get("sources", [])],
                "audits": [{"id": names[key], "passed": audit["passed"],
                            "items": dict(Counter(row["status"] for row in audit.get("items", {}).values())),
                            "side_effects": len(audit.get("side_effects", [])),
                            "protected_paths_changed": dict(Counter(
                                row["source"] for row in audit.get("preservation_checks", []) if not row["passed"])),
                            **({"release": audit["preservation_release"]["status"]}
                               if "preservation_release" in audit else {})} for key, audit in audits.items()]},
                # A failed review is evidence only if the whole audit completed.
                report["status"] == "withheld" and (set(audits) != set(report.get("sources", []))
                                                    or all(audit["passed"] for audit in audits.values())),
                merge=_merge_inputs(rounds, number, report["policy"]["sources"], report["policy"].get("carried")))
        if "selection_policy" in rd:
            add("selection", f"r{number}", rd["selection_policy"], {"improved": rd.get("improved", False)},
                rd["selected"] is None)
    return found


def observe(rounds):
    """Counts for each development round, whether or not it had anything to select."""
    out = []
    for rd in rounds:
        items = [item for case in rd["cases"] for item in case.get("items", [])]
        arms = list(rd["candidates"].values())
        compared = [arm["comparison"] for arm in arms]
        spent = [metrics(arm["runs"]) for arm in arms]
        selected = rd.get("selected")
        out.append({
            "round": rd["round"], "routes": dict(Counter(case["route"] for case in rd["cases"])),
            "findings": {"total": len(items),
                         "confirmed": sum(i.get("validity", {}).get("status") == "confirmed" for i in items),
                         "feasible": sum(i.get("feasibility", {}).get("status") == "possible" for i in items)},
            "plan_reviews": dict(Counter(i["plan_review"]["status"] for i in items if "plan_review" in i)),
            "repairs": dict(Counter(f"{step['outcome']}/{step.get('stage')}" for case in rd["cases"]
                                    for step in case.get("repair_steps", []))),
            "composition": (rd.get("composition") or {}).get("status"),
            "candidates": {"measured": len(arms), "eligible": sum(c["eligible"] for c in compared),
                           "withheld": sum("withheld" in c for c in compared),
                           "regressed": sum(any(p.get("delta", 0) < 0 or p.get("new_violations") or
                                                p.get("readiness_regressed") for p in c["pairs"].values())
                                            for c in compared),
                           "unscored": sum(any("delta" not in p for p in c["pairs"].values()) for c in compared)},
            "selected": "withheld" if selected is None else
                        "kept" if selected == rd.get("exploration_baseline") else "changed",
            "improved": rd.get("improved", False),
            "trial_cost": {"task_calls": sum(m["task_calls"] for m in spent),
                           "tokens": sum(m["input_tokens"] + m["output_tokens"] for m in spent)}})
    return out


def stop_reason(cp, rounds):
    last = cp["rounds"][-1] if cp["rounds"] else {}
    if cp.get("rubric_blocked") or cp.get("evidence_blocked") or cp.get("evaluator_issues"):
        return "held"
    if cp.get("stop_reason"):
        return "budget"
    # A joint search goes on within a phase to lower the cost, but solved cases leave a new policy nothing to improve.
    if last.get("solved") or all(is_ready(run) and run_score(run) == 1 for run in cp["runs"].values()):
        return "goal_reached"
    if cp.get("human_attention"):
        return "no_improvement"
    return "round_limit" if len(cp["rounds"]) >= rounds else "nothing_to_change"


async def _arm(task, graph, call, store, run_id, rounds, start):
    """Run just Layer 1 from a shared baseline, with independent checkpoints and memories."""
    await graph.ainvoke({"checkpoint": deepcopy(start)})
    cp = store.get(run_id)["checkpoint"]
    if stop_reason(cp, rounds) in ("held", "budget"):
        raise ValueError("benchmark evaluation was held or ran out of requests")
    return cp, await evaluate(call, cp["spec"], cp["pipeline"], task["final"])



def _round(decision):
    return int(re.search(r"(?:^|\.)r(\d+)", decision["id"]).group(1))


def _paired_decisions(module, current, proposed, repaired=({}, {})):
    """Compare the decisions that both arms made in the same place, from the same pipeline, on the same input.

    A planning decision also carries the digest of everything its repair started from (`context`). `unattributed`
    counts the decisions that differ in input or were reached by one arm, up to and including the round of the first
    changed decision: nothing the proposed code decided can have caused them, so a gain may come from them instead.
    `repaired` holds each arm's candidate by the decision ID of its case, whether or not the case had an order to
    decide. Up to that round, a candidate that differs where no decision changed is unattributed in the same way.
    """
    old, new = ({row["id"]: row for row in rows} for rows in (current, proposed))
    both = old.keys() & new.keys()
    same = [key for key in both if all(old[key].get(field) == new[key].get(field)
                                       for field in ("parent", "offered", "merge", "context"))]
    changed = [key for key in same
               if _decision(module, old[key], old[key]["chosen"]) != _decision(module, new[key], new[key]["chosen"])]
    first = min((_round(old[key]) for key in changed), default=0)
    unattributed = {key for rows in (old, new) for key, row in rows.items() if key not in same and _round(row) <= first}
    unattributed |= {key for key in repaired[0].keys() | repaired[1].keys() if key not in changed
                     and _round({"id": key}) <= first and repaired[0].get(key) != repaired[1].get(key)}
    return {"module": module, "current": len(old), "proposed": len(new), "matched": len(same),
            "mismatched": len(both) - len(same), "changed": len(changed), "unattributed": len(unattributed)}


def _unverified(counts, interrupted):
    """Why a comparison says nothing about the proposed code, or None when it tested a changed decision."""
    if interrupted:
        return "interrupted"
    if counts.get("unattributed"):
        return "unmatched_before_change"
    if counts["changed"]:
        return None
    if counts["matched"]:
        return "same_decision"
    if counts["mismatched"]:
        return "input_mismatch"
    return "reached_by_one_arm" if counts["current"] or counts["proposed"] else "not_reached"


def _unfinished(case):
    return bool(case.get("incomplete")) or case["route"] == "error"


def _lost(round_state):
    """What of a round did not finish beyond its cases: a redesign whose request failed, worked examples with a design
    run or grade request that was lost, and each candidate with a case whose run, grade or blind pair-check request was
    lost. A wrong output is graded and is no loss."""
    found = {(stage,) for stage in ("redesign", "few_shot") if (round_state.get(stage) or {}).get("incomplete")}
    found |= {("candidate", key) for key, checks in (round_state.get("evaluator_checks") or {}).items()
              if any(check.get("status") == "error" for check in checks.values())}
    return found | {("candidate", key) for key, arm in (round_state.get("candidates") or {}).items()
                    if any("error" in pair for pair in arm.get("comparison", {}).get("pairs", {}).values())}


def _interrupted(rounds, inherited, parted=False):
    """The places of cases whose diagnosis, planning, repair or audit did not finish, and of the redesign or candidate
    measurements that did not, except those in `inherited`: (round, case id, redesign or candidate id) of what was
    already unfinished in the state both arms started from. With `parted` the arms parted before the repairs, so an
    unfinished repair is each arm's own even in an inherited case. Worked examples of a later round that reused the
    design runs both arms received (("design_runs", pipeline digest) in `inherited`) report that same shared loss."""
    def own(case):
        return parted and any(step.get("incomplete") for step in case.get("repair_steps", []))

    def shared(rd, key):
        return (rd["round"], key) in inherited or (
            key == ("few_shot",) and ("design_runs", rd.get("exploration_baseline")) in inherited)
    cases = [f"r{rd['round']}c{index}" for rd in rounds for index, case in enumerate(rd["cases"], 1)
             if _unfinished(case) and ((rd["round"], case["case_id"]) not in inherited or own(case))]
    return sorted([*cases, *(f"r{rd['round']}:{'/'.join(key)}" for rd in rounds for key in _lost(rd)
                             if not shared(rd, key))])


def _inherited(start, plans):
    """The unfinished cases of the round in which the arms part that both arms received as they were."""
    number = len(start.get("rounds", [])) + 1
    found = {(number, key) for key in _lost(start)}
    cache = start.get("design_runs")
    if cache and lost_runs(cache["runs"]):
        # A later round on the same pipeline reuses these design runs instead of asking again.
        found.add(("design_runs", cache["pipeline_id"]))
    if plans is None:
        return found | {(number, case["case_id"]) for case in start.get("cases") or [] if _unfinished(case)}
    for key, entry in plans["cases"].items():
        result = deepcopy(entry["state"]["result"])
        if not entry["state"].get("failed"):
            note_gaps(result)  # What each arm's finish stage marks on the shared findings alone.
        if result.get("incomplete"):
            found.add((number, key))
    return found


async def _compare(task, module, current, proposed, bench_call, directory, rounds, patience):
    """Run one independent task under both versions of `module`; every other module is the same in both arms."""
    row = {"project": task["project"]}
    if isinstance(bench_call, dict):
        bench_call = bench_call[task["project"]]
    # Requests before the arms part, of each arm after that, and of checking a gain.
    cost = row["cost"] = dict.fromkeys(("shared", "current", "proposed", "checks"))
    clients = {}
    try:
        path = Path(directory, digest(task["project"]))
        with Store(path / "proposed.sqlite") as store, Store(path / "current.sqlite") as control:
            call = clients["proposed"] = bench_call()
            run_id = store.begin(task["project"], task, {"policies": digest(proposed)})["id"]
            graph = build_graph(call, task, store, run_id, None, rounds, patience=patience,
                                policies=proposed, dev_only=True, weighted=True)
            # Both arms continue from this one state, so its requests are charged to both budgets but spent once.
            await graph.ainvoke({"checkpoint": {}}, interrupt_before=[FORKS[module]])
            start = store.get(run_id)["checkpoint"]
            if start.get("phase") != FORKS[module]:
                raise ValueError(f"the shared part of the benchmark ended before {FORKS[module]}")
            plans = {"prepare": True, "cases": {}} if module == "planning" else None
            token = shared_plans.set(plans)
            try:
                if plans:
                    # The round's findings, reviews and plans: asked once, then copied into both arms.
                    await graph.ainvoke({"checkpoint": deepcopy(start)}, interrupt_before=["collect"])
                    plans["prepare"] = False
                shared = cost["shared"] = _spent(call)
                other = clients["current"] = bench_call()
                if other.remaining != call.remaining:
                    other.max_calls = call.remaining
                base_id = control.begin(task["project"], task, {"policies": digest(current)})["id"]
                base_graph = build_graph(other, task, control, base_id, None, rounds, patience=patience,
                                         policies=current, dev_only=True, weighted=True)
                trial_cp, trial = await _arm(task, graph, call, store, run_id, rounds, start)
                searched = _spent(call)
                cost["proposed"] = _spent(call, shared) if shared else None
                base_cp, base = await _arm(task, base_graph, other, control, base_id, rounds, start)
                cost["current"] = _spent(other)
            finally:
                shared_plans.reset(token)
            result = comparison(base, trial)
            pairs = result["pairs"].values()
            logs = {name: decisions(1, cp["rounds"]) for name, cp in (("current", base_cp), ("proposed", trial_cp))}
            # Fallbacks and interrupted audits in either arm can make the other version look better.
            logged = [d for log in logs.values() for entries in log.values() for d in entries]
            # Not so a decision made before the arms parted that both received as it was. Modules decide in this order.
            number, stages = len(start.get("rounds", [])) + 1, ["planning", "composition", "selection"]
            own = [d for arm, log in logs.items() for name, entries in log.items() for d in entries
                   if not ((_round(d) < number or _round(d) == number and stages.index(name) < stages.index(module))
                           and d in logs["proposed" if arm == "current" else "current"][name])]
            # A planning repair's candidate is part of its outcome, also in a case that had no order to decide.
            repaired = [{f"phase1.r{rd['round']}c{index}.planning": case.get("candidate") for rd in cp["rounds"]
                         for index, case in enumerate(rd["cases"], 1)} for cp in (base_cp, trial_cp)
                        ] if module == "planning" else ({}, {})
            counts = row["decisions"] = _paired_decisions(module, logs["current"][module], logs["proposed"][module], repaired)
            inherited = _inherited(start, plans)
            stopped = {name: _interrupted(cp["rounds"], inherited, plans is not None) for name, cp in (("current", base_cp), ("proposed", trial_cp))}
            # Only an interruption that both arms inherited from the shared state affects them equally. Two arms that
            # stop at the same place after they parted stopped twice.
            if stopped["current"] or stopped["proposed"]:
                counts["interrupted"] = stopped
            untested = _unverified(counts, "interrupted" in counts)
            try:
                # The ID check of the proposal, on the inputs this task gave the proposed code. No request is made.
                await _check_relabelled(module, proposed[module],
                                        [d for d in logs["proposed"][module] if "policy_failed" not in d])
                renamed = None
            except (ValueError, OSError) as error:
                renamed = str(error)
            if any("policy_failed" in d for d in logged):
                status = "policy_failed"
            elif renamed:
                status, row["reason"] = "policy_failed", renamed
            elif any("delta" in pair and (pair["delta"] < 0 or pair["new_violations"] or pair["readiness_regressed"])
                     for pair in pairs):
                status = "regressed"
            elif any(d["uncertain"] for d in own) or any("delta" not in pair for pair in pairs):
                status = "incomplete"
            elif untested:
                # A higher score is no merit of code that never decided differently on the same input.
                status, row["reason"] = "unverified", untested
            elif not set(QUALITY_SIGNALS) & set(result["improvements"]):
                status = "tie"
            else:
                status = "unconfirmed"
                if base_cp["pipeline"] != trial_cp["pipeline"]:
                    checks = await pair_checks(call, trial_cp["spec"], task["final"], base, trial)
                    if all(check["status"] == "stable" for check in checks.values()):
                        status = "improved"
            cost["checks"] = _spent(call, searched) if searched else None
            row.update(status=status, mean_gain=result["mean_gain"], improvements=result["improvements"],
                       **{name: {"pipeline": digest(cp["pipeline"]), "rounds": len(cp["rounds"]),
                                 "mean_score": metrics(runs)["mean_score"]}
                          for name, cp, runs in (("current", base_cp, base), ("proposed", trial_cp, trial))})
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        row.update(status="incomplete", reason=f"{type(error).__name__}: {error}")
    row["usage"] = {name: client.stats for name, client in clients.items() if hasattr(client, "stats")}
    cost["total"] = _actual_usage([getattr(client, "stats", None) for client in clients.values()])
    return row


async def _benchmark(tasks, *options):
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for task in tasks:
            rows.append(await _compare(task, *options[:4], directory, *options[4:]))
            status = rows[-1]["status"]
            # A task made for this module must test it; the other tasks also serve to catch regressions.
            if status not in PASSING or (status == "unverified" and "meta_modules" in task):
                break
    return rows


def _history(changes):
    """What earlier phases tried and measured, without benchmark names, cases or error text."""
    return [{"phase": row["phase"], "module": row.get("module", None if "outcome" in row else "selection"),
             "status": row["status"], **{key: row[key] for key in ("outcome", "hypothesis", "expected_effect", "falsifier") if key in row},
             "changed_decisions": sum(entry["changed"] for entry in row.get("replay", [])),
             "benchmark": [result["status"] for result in row.get("benchmark", [])]}
            for row in changes if "hypothesis" in row or "outcome" in row]


def _sha256(source):
    return hashlib.sha256(source.encode()).hexdigest()


def _diff(file, before, after):
    """A unified diff that standard patch tools apply to the previous source."""
    lines = difflib.unified_diff(*(io.StringIO(text, newline="\n").readlines() for text in (before, after)),
                                 f"a/{file}", f"b/{file}")
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def _proposal(reply, citable, policies, offers):
    """Check one reply against the evidence, source and earlier edits that were offered, and apply its edit to a copy."""
    if not isinstance(reply, dict) or "module" not in reply:
        raise ValueError("POLICY must return a module")
    module = reply["module"]
    if not isinstance(module, str) or module not in citable:
        raise ValueError("the module has no decision with a testable alternative")
    fields = REUSE_FIELDS if offers and "reuse_id" in reply else PROPOSAL_FIELDS
    if set(reply) != fields:
        raise ValueError(f"missing or unsupported fields: {', '.join(sorted(set(reply) ^ fields))}")
    for field in REASONS:
        if not isinstance(reply[field], str) or not reply[field].strip():
            raise ValueError(f"POLICY must state {field}")
    cited, known = reply["incidents"], {row["id"] for row in citable[module]}
    if fields is REUSE_FIELDS:
        offer = offers.get(reply["reuse_id"]) if isinstance(reply["reuse_id"], str) else None
        if offer is None or offer["module"] != module:
            raise ValueError(f"the reuse_id was not offered for {module}")
        known = set(offer["incidents"])
    if (not isinstance(cited, list) or not cited or not all(isinstance(key, str) for key in cited)
            or len(set(cited)) != len(cited) or not set(cited) <= known):
        raise ValueError(f"the cited incidents must be offered decisions of {module}")
    version, source = policies[module]["version"], policies[module]["source"]
    if type(reply["base_version"]) is not int or (reply["base_version"], reply["base_sha256"]) != (version, _sha256(source)):
        raise ValueError(f"the edit is not based on the current {module} source")
    if fields is REUSE_FIELDS:
        changed = offer["after_source"]
    else:
        before, after = reply["before"], reply["after"]
        if not isinstance(before, str) or not before or not isinstance(after, str):
            raise ValueError("before must be non-empty text and after must be text")
        start = source.find(before)
        if start < 0 or start != source.rfind(before):
            raise ValueError("before must match exactly one place in the current source")
        changed = source[:start] + after + source[start + len(before):]
    if changed.strip() == source.strip():
        raise ValueError("the edit changes nothing")
    file = f"rsi/policies/{module}.py"
    return {"module": module, "file": file, "from_version": version, "before_sha256": _sha256(source),
            "after_sha256": _sha256(changed), "diff": _diff(file, source, changed), "before_source": source,
            "after_source": changed, "incidents": cited, **{field: reply[field].strip() for field in REASONS},
            **({"reuse_id": reply["reuse_id"]} if fields is REUSE_FIELDS else {})}


def _check_edited(before, after):
    """Accept code for the sandbox only if the edit stayed inside `run` and the imports."""
    check_source(after, 1)

    def fixed(source):
        return [ast.dump(node) for node in ast.parse(source).body if not isinstance(node, (ast.Import, ast.ImportFrom))
                and not (isinstance(node, ast.FunctionDef) and node.name == "run")]

    if fixed(before) != fixed(after):
        raise CodeStepError("an edit may change only the run function and its imports")


async def _repeated(choose, source, offered):
    """One checked decision, made twice in separate processes."""
    answer = await choose(source, offered)
    if await choose(source, offered) != answer:
        raise CodeStepError("the code gave different answers to the same input")
    return answer


async def _decide_both(module, before, after, incident):
    """What the source in force and another one decide on one recorded input."""
    choose = MODULES[module][1]
    try:
        now = await choose(before, incident["offered"])
    except CodeStepError:
        now = incident["chosen"]  # What the built-in decision did when this code failed.
    return (_decision(module, incident, now),
            _decision(module, incident, await _repeated(choose, after, incident["offered"])))


# Fields of a policy input that name other rows of the same input.
LINKS = ("after", "conflicts_with")


def _relabel(module, offered):
    """A copy of one policy input with every opaque ID renamed, and the map back to the recorded IDs.

    Sorted order is kept, so code that breaks ties by ID or by position decides alike. Selection IDs are digests and
    become other digests in the same order. Planning and composition IDs keep their prefix, which in composition tells
    the round and a carried phase; their number gets a block of digits in front, so it sorts as before as text and as
    a number and matches no recorded ID. Encoding each digit as 11..20 preserves both orders while also changing
    the last digit. A prefix alone would let a rule such as endswith("1") pass.
    """
    ids = sorted(row["id"] for row in offered)
    if module == "selection":
        names = dict(zip(ids, sorted(digest(["relabel", key]) for key in ids)))
    else:
        parts = {key: re.fullmatch(r"(.*?)(\d*)", key).groups() for key in ids}
        block = "7" * max(len(number) for _, number in parts.values())
        digits = str.maketrans({str(n): str(11 + n) for n in range(10)})
        names = {key: prefix + block + number.translate(digits) for key, (prefix, number) in parts.items()}
    if [names[key] for key in ids] != sorted(names.values()) or set(names.values()) & set(ids):
        raise ValueError(f"the {module} IDs cannot be renamed in their sorted order")
    rows = [{**row, "id": names[row["id"]], **{field: [names[key] for key in row[field]] for field in LINKS if field in row}}
            for row in deepcopy(offered)]
    return rows, {new: old for old, new in names.items()}


def _restore(module, answer, back):
    """Name a decision made on renamed IDs with the recorded IDs."""
    if module == "selection":
        return back[answer]
    if module == "planning":
        return [back[key] for key in answer]
    return {**answer, "repairs": [back[key] for key in answer["repairs"]]}


async def _check_relabelled(module, source, incidents):
    """Refuse code that decides by the opaque IDs of the recorded inputs rather than by what the rows describe.

    Each input is given again with its IDs renamed one to one; the code must make the same decision, checked like any
    other answer, and in the same order.
    """
    choose = MODULES[module][1]
    for incident in incidents:
        offered, back = _relabel(module, incident["offered"])
        if _restore(module, await choose(source, offered), back) != await choose(source, incident["offered"]):
            raise CodeStepError(f"the decision on {incident['id']} changed when its IDs were renamed")


def incident_pattern(module, incident):
    """The structure that two incidents of different tasks must share before one can inform the other."""
    offered, outcome = incident["offered"], incident["outcome"]
    if module == "composition":
        failed = [audit for audit in outcome["audits"] if not audit["passed"]]
        return {"audit": incident["chosen"]["audit"], "status": outcome["status"],
                "conflicts": any(row["conflicts_with"] for row in offered),
                "failed_checks": [name for name, hit in (
                    ("items", any(set(audit["items"]) - {"reflected"} for audit in failed)),
                    ("side_effects", any(audit["side_effects"] for audit in failed)),
                    ("protected_paths", any(audit["protected_paths_changed"] for audit in failed))) if hit]}
    if module == "planning":
        step = {row["id"]: row["edit_step_index"] for row in offered}
        result = {row["id"]: row["outcome"] for row in outcome["repairs"]}
        shared = [pair for pair in combinations(incident["chosen"], 2) if step[pair[0]] is not None and step[pair[0]] == step[pair[1]]]
        return {"same_step": bool(shared), "dependencies": any(row["after"] for row in offered),
                "accepted": "verified" in result.values(),
                "lost_behind_accepted": any(result.get(first) == "verified" and result.get(second) not in ("verified", "covered")
                                            for first, second in shared),
                "rejected_at": sorted({str(row["stage"]) for row in outcome["repairs"] if row["outcome"] == "rejected"})}
    chosen = next(row for row in offered if row["id"] == incident["chosen"])
    quality = ("mean_gain", "readiness_gain", "resolved_violations", "criteria_gain")
    return {"quality_differs": len({tuple(row[name] for name in quality) for row in offered}) > 1,
            "largest_gain": chosen["mean_gain"] == max(row["mean_gain"] for row in offered),
            "fewest_calls": chosen["task_calls"] == min(row["task_calls"] for row in offered),
            "smallest": chosen["pipeline_chars"] == min(row["pipeline_chars"] for row in offered),
            "improved": outcome["improved"]}


async def _transfers(memory, citable, policies, changes):
    """Try the edits of other runs on the current incidents they fit. Returns (rows to show, reusable edits by id, trace).

    A row holds only counts and what the current input leads to; where an edit came from stays in the trace.
    """
    tried = {(row.get("module", "selection"), row["after_source"].strip()) for row in changes if "after_source" in row}
    failed = {edit["after_sha256"] for edit in memory["edits"] if edit.get("rolled_back")}
    groups, trace = {}, []
    for edit in memory["edits"]:
        module = edit["module"]
        entry = {"run_id": edit["run_id"], "phase": edit["phase"], "module": module, "use": "excluded"}
        trace.append(entry)
        if edit["use"] == "excluded":
            entry["reason"] = edit["reason"]
            continue
        rows = [row for row in citable.get(module, []) if incident_pattern(module, row) in edit["patterns"]]
        before, after = policies[module]["source"], edit["after_source"]
        if edit["before_sha256"] != _sha256(before):
            entry["reason"] = "other_base_source"
        elif (module, after.strip()) in tried:
            entry["reason"] = "already_tried"
        elif not rows:
            entry["reason"] = "no_matching_incident"
        else:
            try:
                _check_edited(before, after)
                pairs = [(row, *await _decide_both(module, before, after, row)) for row in rows]
            except (ValueError, OSError):
                entry["reason"] = "not_executable"
                continue
            effects = [{"incident": row["id"], "pattern": incident_pattern(module, row), "current": now, "earlier_edit": new}
                       for row, now, new in pairs if new != now]
            if effects:
                # Historical runs can predate the ID check. Do not spend this phase's only proposal on a known failure.
                if edit["use"] == "reusable":
                    try:
                        await _check_relabelled(module, after, citable[module])
                    except (ValueError, OSError):
                        entry["reason"] = "renaming_failed"
                        continue
                # Different edits with the same effect here are one piece of advice.
                groups.setdefault((module, digest(effects)), (effects, []))[1].append((edit, entry))
            else:
                entry["reason"] = "same_decision"
    shown, offers, ranked = [], {}, []
    for (module, _), (effects, members) in groups.items():
        # Tasks are counted once, however many runs or edits were compared on them.
        counts = {name: len({key for edit, _ in members for key in edit[name]}) for name in ("improved", "regressed")}
        row = {"module": module, "decisions": effects, "improved_tasks": counts["improved"],
               "regressed_tasks": counts["regressed"], "rolled_back": sum(bool(edit.get("rolled_back")) for edit, _ in members)}
        usable = [edit for edit, _ in members if edit["use"] == "reusable" and edit["after_sha256"] not in failed]
        best = min(usable, key=lambda edit: (-len(edit["improved"]), edit["after_sha256"]), default=None)
        ranked.append(((best is None, -counts["improved"], counts["regressed"]), row, best, members))
    for _, row, best, members in sorted(ranked, key=lambda entry: entry[0]):
        module, used = row["module"], {}
        if sum(other["module"] == module for other in shown) >= MAX_TRANSFERS:
            for _, entry in members:
                entry["reason"] = "over_limit"
            continue
        if best:
            incidents = [effect["incident"] for effect in row["decisions"]]
            # Incident names repeat across projects. Bind the offer to what the module would actually receive.
            inputs = {item["id"]: _decision_input_digest(item) for item in citable[module] if item["id"] in incidents}
            used = {"reuse_id": digest([module, policies[module]["version"], best["before_sha256"],
                                        best["after_sha256"], inputs])[:16]}
            offers[used["reuse_id"]] = {"module": module, "incidents": incidents, "after_source": best["after_source"]}
        shown.append({**row, **used})
        for edit, entry in members:
            entry.update(use="offered" if edit is best else "evidence", **used)
    return shown, offers, trace


def _decision_input_digest(incident):
    """Cover the policy input and the local context used to interpret a composition."""
    context = {"parent": incident["parent"], "offered": incident["offered"]}
    if "merge" in incident:
        current, repairs, compared = incident["merge"]
        context["merge"] = [current, repairs, sorted(compared)]
    return digest(context)


async def layer2(call, policies, phase, rounds_log, tasks, bench_call, rounds, patience, reserve, *, changes=(),
                 cost_repeats=0, save=lambda change: None, memory=None, check_memory=lambda: None, next_round=0):
    """At most one proposed change to one module. Returns its record; `to_version` is set only on adoption.

    `memory` (rsi.policy_memory) holds verified changes of other runs. They only inform this one proposal.
    `check_memory` raises ValueError once a source of it was decided against or altered.
    `next_round` is what must remain for the next phase to start a round (rsi.workflow.round_reserve), None if it cannot.
    """
    number = phase["phase"]
    found = decisions(number, rounds_log)
    citable = {name: rows for name, rows in ((name, [row for row in rows if row["alternatives"] and not row["uncertain"]])
                                             for name, rows in found.items()) if rows}
    stages = []
    change = {"phase": number, "diagnosis": {
        "rounds": observe(rounds_log), "decisions": {name: len(rows) for name, rows in found.items()},
        "testable": {name: len(rows) for name, rows in citable.items()}}}

    def begin(stage):
        """Open the next verification stage; the one before it has passed."""
        if stages:
            stages[-1]["status"] = "passed"
        stages.append({"stage": stage, "status": "running"})
        change["verification"] = stages

    def close(status, outcome, reason, **extra):
        if stages:
            stages[-1]["status"] = {"adopted": "passed", "rejected": "failed"}.get(status, status)
        return {**change, "status": status, "outcome": outcome, "reason": reason, **extra,
                **({"meta_usage": _meta_usage(change)} if "benchmark" in change else {})}

    if not citable:
        return close("skipped", "no_evidence", "No module made a settled decision that had a testable alternative.")
    if not tasks:
        return close("skipped", "no_benchmark", "No independent benchmark task was supplied.")
    if not any(name in task.get("meta_modules", MODULES) for task in tasks for name in citable):
        # Any proposal would be held at its benchmark stage, so it is not requested.
        return close("held", "no_benchmark", f"No independent benchmark task applies to {', '.join(citable)}.")
    remaining = getattr(call, "remaining", None)
    if next_round is None or isinstance(remaining, int) and remaining < next_round + 1:
        # A change could only be tried in a round that the remaining requests cannot start.
        return close("skipped", "insufficient_budget", "No development case can be scheduled in the next phase."
                     if next_round is None else f"{remaining} requests remain; the proposal needs 1 and the next "
                     f"phase {next_round} to start a round.")
    # The latest decisions describe the policy's remaining problems best.
    citable = {name: rows[-MAX_INCIDENTS:] for name, rows in citable.items()}
    shown, offers = [], {}
    if memory:
        try:
            check_memory()
        except ValueError as error:
            return close("skipped", "memory_changed", str(error))
        shown, offers, change["transfer"] = await _transfers(memory, citable, policies, changes)
    token = request_reserve.set(reserve)
    try:
        reply = await call("POLICY", {
            "modules": {name: {"source": policies[name]["source"], "version": policies[name]["version"],
                               "source_sha256": _sha256(policies[name]["source"]),
                               "incidents": [{k: row[k] for k in INCIDENT_FIELDS if k in row} for row in rows]}
                        for name, rows in citable.items()},
            "stop": phase["stop"], "rounds": change["diagnosis"]["rounds"], "history": _history(changes),
            **({"transfer": shown} if shown else {})})
    except (RuntimeError, OSError) as error:
        return close("skipped", "unavailable", f"The proposal request did not complete: {error}")
    except ValueError as error:
        return close("rejected", "invalid_proposal", f"Invalid proposal: {error}")
    finally:
        request_reserve.reset(token)
    if isinstance(reply, dict) and "module" in reply and reply["module"] is None:
        reason = reply.get("reason")
        return close("skipped", "abstained", reason.strip() if isinstance(reason, str) and reason.strip()
                     else "The optimizer proposed no change.")
    try:
        begin("edit")
        change.update(_proposal(reply, citable, policies, offers))
        module, before, after = change["module"], change["before_source"], change["after_source"]
        tried = {row["after_source"].strip() for row in changes
                 if row.get("module", "selection") == module and "after_source" in row}
        if after.strip() in tried:
            return close("skipped", "repeated", f"This {module} code was already tried in an earlier phase.")
        begin("static")
        _check_edited(before, after)
        begin("contract")
        choose, replay = MODULES[module][1], []
        for offered in CONTRACT_INPUTS[module]:
            await _repeated(choose, after, offered)
        begin("replay")
        # Replay the recorded inputs, not the recorded answers, under both versions.
        for incident in citable[module]:
            now, new = await _decide_both(module, before, after, incident)
            replay.append({"incident": incident["id"], "cited": incident["id"] in change["incidents"],
                           "input_sha256": _decision_input_digest(incident),
                           "current": now, "proposed": new, "changed": new != now})
        change["replay"] = replay
    except (ValueError, OSError) as error:
        return close("rejected", "invalid_proposal", f"Invalid proposal: {error}")
    if not any(row["changed"] and row["cited"] for row in replay):
        return close("rejected", "decision_unchanged", "Replaying the cited decisions gave the same answers.")
    try:
        # Part of the replay stage of a new proposal; replay_v2 does not ask it of stored records.
        await _check_relabelled(module, after, citable[module])
    except (ValueError, OSError) as error:
        return close("rejected", "invalid_proposal", f"Invalid proposal: {error}")
    begin("benchmark")
    tasks = [task for task in tasks if module in task.get("meta_modules", MODULES)]
    if not tasks:
        return close("held", "no_benchmark", f"No independent benchmark task applies to {module}.")
    save(change)
    current = _sources(policies)
    options = (module, current, {**current, module: after}, bench_call, rounds, patience)
    results = change["benchmark"] = await _benchmark(tasks, *options)
    statuses = [row["status"] for row in results]
    if statuses[-1] not in PASSING:
        return close("rejected", "benchmark_failed", f"{results[-1]['project']}: {statuses[-1]}")
    targets = {task["project"] for task in tasks if "meta_modules" in task}
    untested = [row for row in results if row["status"] == "unverified"]
    if len(untested) == len(results) or any(row["project"] in targets for row in untested):
        return close("held", "unverified", "The changed decision was not tested on " + ", ".join(
            f"{row['project']} ({row['reason']})" for row in untested) + ".")
    version = 1 + max([policies[module]["version"], *(row["to_version"] for row in changes
                       if row.get("module", "selection") == module and "to_version" in row)])

    def adopt(outcome, reason):
        if shown:
            # The proposal saw evidence of other runs; one may have been decided against during the comparison.
            try:
                check_memory()
            except ValueError as error:
                return close("held", "memory_changed", str(error))
        return close("adopted", outcome, reason, to_version=version)
    if "improved" in statuses:
        return adopt("quality_improved", "Held-back cases improved on " + ", ".join(
            row["project"] for row in results if row["status"] == "improved") + " and none regressed.")
    # Equal quality: a lower cost counts only where the decision changed, and only if repeating the comparison confirms it.
    exercised = {row["project"] for row in results if row["status"] in EXERCISED}

    def tested(rows):
        return [row for row in rows if row["project"] in exercised and row["status"] in EXERCISED]

    runs = [tested(results)]
    first = cost_saving(runs)
    if first["saved"] is False:
        return close("rejected", "no_gain", "No benchmark task improved on its held-back cases or cost less.")
    if first["saved"] is None or not cost_repeats:
        return close("held", "cost_unverified", "Quality was equal. " + (
            first.get("reason") or "The lower cost needs repeated comparisons, and no repeat budget was given."))
    change["cost_runs"] = []
    for _ in range(cost_repeats):
        rows = await _benchmark(tasks, *options)
        change["cost_runs"].append(rows)
        runs.append(tested(rows))
        if rows[-1]["status"] == "incomplete":
            return close("held", "cost_unverified", "A repeated comparison was incomplete.")
        if rows[-1]["status"] not in PASSING:
            return close("rejected", "cost_not_repeated", "A repeated comparison did not keep quality.")
        if len(runs[-1]) != len(exercised):
            return close("held", "cost_unverified", "A repeated comparison did not test the changed decision again.")
    verdict = change["cost"] = cost_saving(runs)
    if verdict["saved"] is None:
        return close("held", "cost_unverified", verdict["reason"])
    if not verdict["saved"]:
        return close("rejected", "cost_not_repeated", "The saving did not exceed the variation between repetitions.")
    saving = (f"a cost at least {verdict['reduction']:.6g} USD lower" if verdict.get("unit") == "usd"
              else f"at least {verdict['reduction']} fewer requests")
    return adopt("cost_reduced", f"Equal quality with {saving} in {len(runs)} comparisons.")


async def _replay_change(change, rounds, versions, phase_versions):
    """Run the stored sources of one edit on its recorded decisions again. Returns (result, details)."""
    for present, reason in (("after_source" in change, "This change stored no edit."),
                            ("before_sha256" in change, "The record predates v2.2 and holds no source hashes."),
                            (change.get("replay"), "The edit was refused before its decisions were replayed."),
                            (rounds, "The development rounds of this phase are not stored.")):
        if not present:
            return "unavailable", {"reason": reason}
    module, number = change["module"], change["from_version"]
    sources = {side: change[f"{side}_source"] for side in ("before", "after")}
    hashes = {side: _sha256(source) for side, source in sources.items()}
    checks = {"known_module": module in MODULES,
              "file": change["file"] == f"rsi/policies/{module}.py",
              **{f"{side}_sha256": hashes[side] == change[f"{side}_sha256"] for side in sources},
              "base_version": (phase_versions.get(module, number) == number
                               and versions.get((module, number), hashes["before"]) == hashes["before"]),
              "diff": _diff(change["file"], sources["before"], sources["after"]) == change["diff"],
              "cited_incidents": sorted(row["incident"] for row in change["replay"] if row["cited"]) == sorted(change["incidents"])}
    if not all(checks.values()):
        return "mismatch", {"checks": checks, "reason": "The stored edit does not match its own record."}
    try:
        found = {row["id"]: row for row in decisions(change["phase"], rounds)[module]
                 if row["alternatives"] and not row["uncertain"]}
    except (KeyError, TypeError, IndexError, ValueError, StopIteration):
        return "mismatch", {"checks": checks, "reason": "The stored rounds cannot reconstruct the incident."}
    checks["replayed_incidents"] = [row["incident"] for row in change["replay"]] == list(found)[-MAX_INCIDENTS:]
    choose, rows = MODULES[module][1], []
    for recorded in change["replay"]:
        row = {"incident": recorded["incident"], "cited": recorded["cited"]}
        rows.append(row)
        incident = found.get(recorded["incident"])
        if incident is None:
            row.update(result="mismatch", differs=["incident"])
            continue
        if "input_sha256" in recorded and _decision_input_digest(incident) != recorded["input_sha256"]:
            row.update(result="mismatch", differs=["input_sha256"])
            continue
        made = _decision(module, incident, incident["chosen"])
        try:
            try:
                now = _decision(module, incident, await _repeated(choose, sources["before"], incident["offered"]))
            except CodeStepError:
                if "policy_failed" not in incident:
                    raise
                now = made  # The run used the built-in decision when this code failed.
            new = _decision(module, incident, await _repeated(choose, sources["after"], incident["offered"]))
        except CodeStepError as error:
            row.update(result="unavailable", reason=str(error))
            continue
        differs = [name for name, same in (("actual_decision", now == made), ("current", now == recorded["current"]),
                                           ("proposed", new == recorded["proposed"]),
                                           ("changed", (new != now) == recorded["changed"])) if not same]
        row.update(current=now, proposed=new, result="mismatch" if differs else "changed" if new != now else "unchanged",
                   **({"differs": differs} if differs else {}))
    # One decision that cannot be confirmed leaves the whole edit unconfirmed.
    results = [row["result"] for row in rows]
    if not checks["replayed_incidents"]:
        results.append("mismatch")
    cited = [row["result"] for row in rows if row["cited"]]
    return (next((name for name in ("mismatch", "unavailable") if name in results), None)
            or ("changed" if "changed" in cited else "unchanged")), {"checks": checks, "decisions": rows}


async def replay_v2(checkpoint):
    """Check every stored module edit of a run against its recorded development decisions, without a model or a task."""
    if "v2" not in checkpoint:
        raise ValueError("This run has no v2 record")
    state, versions, report, in_force = checkpoint["v2"], {}, [], {}
    phases = {row["phase"]: row for row in state["phases"]}
    pending = state.get("pending_change")
    for change in [*state["changes"], *([{"status": "running", **pending}] if pending else [])]:
        # The rounds of a phase move to its record only when its proposal is settled.
        phase = phases.get(change["phase"], {})
        rounds = phase.get("round_log") or (checkpoint.get("rounds") if change["phase"] == len(state["phases"]) else None)
        # A phase records the versions it ran under; a rollback at its end changes the base of its proposal.
        current = in_force.setdefault(change["phase"], dict(phase.get("policy_versions", {})))
        if change["status"] == "rolled_back" and "restored_version" in change:
            current[change["module"]] = change["restored_version"]
        try:
            result, details = await _replay_change(change, rounds, versions, current)
        except (KeyError, TypeError, AttributeError, ValueError, StopIteration) as error:
            result, details = "unavailable", {"reason": f"The stored record cannot be read: {type(error).__name__}: {error}"}
        report.append({**{key: change[key] for key in ("phase", "module", "from_version", "to_version", "status", "outcome",
                                                       "before_sha256", "after_sha256") if key in change},
                       "result": result, **details})
        if "to_version" in change and "after_sha256" in change:
            versions[change["module"], change["to_version"]] = change["after_sha256"]
    return report


def _restore_state(saved):
    """Continue a checkpoint written when selection was the only replaceable module."""
    state = dict(saved or {"stage": "layer1", "phases": [], "changes": []})
    selection = state.pop("policy", None)
    if "policies" not in state:
        state["policies"] = {name: {"version": 0, "source": source} for name, (source, _) in MODULES.items()}
        if selection:
            state["policies"]["selection"] = selection
    return state


def _roll_back(state, rounds):
    """Return an adopted module to its previous version if its code failed on a real decision of this phase."""
    number = len(state["phases"])
    for module, rows in decisions(number, rounds).items():
        policy = state["policies"][module]
        origin = next((row for row in state["changes"] if row.get("module", "selection") == module
                       and row.get("to_version") == policy["version"]), None)
        if origin and any("policy_failed" in row for row in rows):
            state["policies"][module] = {"version": origin["from_version"], "source": origin["before_source"]}
            state["changes"].append({
                "phase": number, "module": module, "from_version": policy["version"], "status": "rolled_back",
                "outcome": "policy_failed", "restored_version": origin["from_version"],
                "reason": f"Version {policy['version']} of the {module} code failed during the phase."})


def _with_profiles(factory, profiles):
    """A benchmark client factory whose clients all use the role profiles chosen for the optimized task."""
    def client():
        made = factory()
        made.role_parameters.update(profiles)
        return made
    return client


async def run_v2(call, manifest, store, record, *, phases, rounds=MAX_PHASE_ROUNDS, tasks=(), bench_call=None,
                 patience=DEFAULT_PATIENCE, checkpointer=None, cost_repeats=0, memory=None):
    """Advance to review. bench_call is a fresh-client factory or one such factory per benchmark project.

    `memory` is the result of rsi.policy_memory.load_policy_memory for this manifest and these tasks.
    No R7 reply of any of its graphs may show a held-out input of the target, a benchmark task or the role validation.
    """
    with held_elsewhere(manifest, *role_validation(manifest), *tasks):
        return await _run_v2(call, manifest, store, record, phases=phases, rounds=rounds, tasks=tasks,
                             bench_call=bench_call, patience=patience, checkpointer=checkpointer,
                             cost_repeats=cost_repeats, memory=memory)


async def _run_v2(call, manifest, store, record, *, phases, rounds=MAX_PHASE_ROUNDS, tasks=(), bench_call=None,
                  patience=DEFAULT_PATIENCE, checkpointer=None, cost_repeats=0, memory=None):
    manifest = resolve_layers(manifest)
    validate_v2(manifest, tasks, phases, rounds, cost_repeats, patience)
    if tasks and phases > 1 and bench_call is None:
        raise ValueError("Benchmark tasks require a separate model client factory")
    # The stored run, not the caller's copy of it: a record read before an interruption holds an older checkpoint.
    run_id = record["id"]
    stored = store.get(run_id)
    cp = stored["checkpoint"]
    state = _restore_state(cp.get("v2"))
    known = provenance(manifest, tasks, memory)

    def check_memory():
        """Without a memory there is no other run to look up."""
    if memory:
        from .policy_memory import (  # It imports this module.
            check_policy_memory,
            check_sources,
        )
        # The sources may have been decided or altered since the memory was read.
        memory = await check_policy_memory(store, memory, manifest, tasks)
        check_memory = partial(check_sources, store, memory)
    settings = {"phases": phases, "rounds": rounds, "patience": patience, "cost_repeats": cost_repeats}
    # Checkpoints before these were kept were started by the command line, which records them in its configuration.
    config = stored["config"]
    expected = state.get("settings") or {key: value for key, value in (
        ("phases", config.get("v2", {}).get("phases")), ("rounds", config.get("rounds")),
        ("patience", config.get("patience")), ("cost_repeats", config.get("v2", {}).get("meta_cost_repeats")))
        if value is not None}
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError("A run must continue with the phases, rounds, patience and cost repeats it was started with")
    # The fingerprints below hold only inputs, so a changed reference answer would pass them.
    if digest(resolve_layers(stored["manifest"])) != digest(manifest):
        raise ValueError("A run must continue with the manifest it was started with")
    # Checked before any request, as the command line does when the run begins.
    baseline_pipeline(manifest, stored["approved_pipeline"])
    check_held_out_examples(stored["approved_pipeline"], *tasks)
    # The memory was read before this run took its approved pipeline, which may show an input of a source's tasks.
    if memory and shown(stored["approved_pipeline"], manifest) & {key for task in memory["tasks"] for key in task["inputs"]}:
        raise ValueError("The approved pipeline shows an input of a policy memory source's tasks")
    if "v2" not in cp:
        # Later runs may learn from this one only if they can tell that their tasks are different.
        # A run the command line started before fingerprints kept case IDs recorded their absence in its configuration.
        # A run started before its target carried its calibration recorded that in its configuration.
        state["provenance"] = next((form for form in (legacy_provenance(known), uncalibrated(known))
                                    if stored["config"].get("v2", {}).get("provenance") == digest(form)), known)
        state["settings"] = settings
        state["tasks"] = digest(list(tasks))
        if memory:
            state["policy_memory"] = {"sources": memory["sources"], "edits": [
                {key: value for key, value in edit.items() if key not in ("after_source", "patterns")} for edit in memory["edits"]]}
    # Runs started before the tasks were recorded here have them only in the configuration of run-v2.
    recorded = [value for value in (state.get("tasks"), stored["config"].get("v2", {}).get("meta_tasks")) if value]
    if tasks and not recorded:
        raise ValueError("This run did not record its benchmark tasks, so it cannot be continued with any; start a new run")
    if any(value != digest(list(tasks)) for value in recorded):
        raise ValueError("A run must continue with the tasks and policy memory it was started with")
    started = state.get("provenance", known)
    if (started != as_recorded(started, known)
            or state.get("policy_memory", {}).get("sources") != (memory or {}).get("sources")):
        raise ValueError("A run must continue with the tasks and policy memory it was started with")
    if "v2" not in cp and stored["status"] == "running":
        # Kept before the first request, so a run interrupted in its role search or first phase still names its tasks.
        # A checkpoint without a phase starts at specify, so saying so changes nothing.
        cp = {"phase": "specify", **cp, "v2": state}
        store.save(run_id, cp)
    # Inputs that an R7 reply of any graph below shows and that are no input of this run's own tasks are kept, so that a
    # run reading this one later sees them (rsi.policy_memory). Inputs of a policy memory source's tasks are refused.
    own = {key for task in (known["target"], *known["meta"], *([known["role_validation"]] if "role_validation" in known else []))
           for key in task["inputs"]}

    def keep(found):
        """Saved before the reply is used, so that an interrupted run still names what it showed."""
        if new := set(found) - own - set(state.get("shown", [])):
            state["shown"] = sorted({*state.get("shown", []), *new})
            saved = store.get(run_id)["checkpoint"]
            if "v2" in saved:
                store.save(run_id, {**saved, "v2": {**saved["v2"], "shown": state["shown"]}})

    if "v2" in cp:  # A resumed run's role search saves this checkpoint too: it carries what keep adds.
        cp = {**cp, "v2": state}
    with watched_examples({key for task in (memory or {}).get("tasks", []) for key in task["inputs"]}, keep):
        if "rsi_model_search" in manifest:
            # Chosen once, before the first phase. Both arms of every comparison and all later phases use the same profiles.
            cp = await configure_run_roles(call, manifest, store, {**stored, "checkpoint": cp},
                                           validate_role_search(manifest["rsi_model_search"]), weighted=True)
            if cp.get("phase") == "rsi_model_search":
                return store.get(run_id)
            profiles = cp["effective_role_parameters"]
            if isinstance(bench_call, dict):
                bench_call = {name: _with_profiles(factory, profiles) for name, factory in bench_call.items()}
            elif bench_call:
                bench_call = _with_profiles(bench_call, profiles)
        while state["stage"] != "final":
            if state["stage"] == "layer1":
                graph = build_graph(call, manifest, store, run_id, stored["approved_pipeline"], rounds, patience=patience,
                                    policies=_sources(state["policies"]), dev_only=True, weighted=True)
                await graph.ainvoke({"checkpoint": {**cp, "v2": state}})
                cp = store.get(run_id)["checkpoint"]
                stop = stop_reason(cp, rounds)
                state["phases"].append({"phase": len(state["phases"]) + 1,
                                        "policy_version": state["policies"]["selection"]["version"],  # v2.0 readers
                                        "policy_versions": {k: row["version"] for k, row in state["policies"].items()},
                                        "stop": stop, "rounds": len(cp["rounds"]), "remaining_requests": call.remaining,
                                        "dev_mean_score": metrics(cp["runs"])["mean_score"]})
                _roll_back(state, cp["rounds"])
                reserve = final_evaluation_cost(manifest, cp["spec"], cp["initial"], cp["pipeline"], traced_runs(cp))
                if stop in CONTINUE and call.remaining <= reserve:
                    state["phases"][-1]["stop"] = stop = "budget"
                state["stage"] = "layer2" if len(state["phases"]) < phases and stop in CONTINUE else "final"
            else:
                if state["stage"] == "testing_policy":
                    # A previous process may already have paid for this trial. Never submit it twice.
                    change = {"phase": len(state["phases"]), **state.get("pending_change", {}), "status": "rejected",
                              "outcome": "interrupted", "reason": "Interrupted policy trial; retained the current version."}
                    for row in change.get("verification", []):
                        if row["status"] == "running":
                            row["status"] = "interrupted"
                else:
                    def save(pending=None):
                        store.save(run_id, {**cp, "v2": {**state, **({"pending_change": pending} if pending else {})}})

                    state["stage"] = "testing_policy"
                    save()
                    reserve = final_evaluation_cost(manifest, cp["spec"], cp["initial"], cp["pipeline"], traced_runs(cp))
                    change = await layer2(call, state["policies"], state["phases"][-1], cp["rounds"], tasks, bench_call,
                                          rounds, patience, reserve, changes=state["changes"], cost_repeats=cost_repeats,
                                          save=save, memory=memory, check_memory=check_memory,
                                          next_round=round_reserve(manifest, cp))
                state.pop("pending_change", None)
                state["changes"].append(change)
                if change["status"] == "adopted":
                    state["policies"][change["module"]] = {"version": change["to_version"], "source": change["after_source"]}
                # The next phase continues from the best pipeline with a fresh round count; its rounds stay on record.
                state["phases"][-1]["round_log"] = cp["rounds"]
                cp = {**{key: value for key, value in cp.items() if key != "human_attention"}, "rounds": [], "phase": "swarm"}
                state["stage"] = "layer1"
            cp = {**cp, "v2": state}
            store.save(run_id, cp)
        graph = build_graph(call, manifest, store, run_id, stored["approved_pipeline"], rounds, checkpointer=checkpointer,
                            patience=patience)
        await run_to_review(graph, run_id, cp, persistent=checkpointer is not None)
        return store.get(run_id)
