"""Whole-pipeline redesign and the pool of partial winners that feeds it.

Item repairs edit one step for one finding. This stage proposes replacement pipelines when the router asks
for a structural change or the item repairs produced nothing selectable. Alternatives are raced: all of
them run on the cases the current pipeline fails, and only the better half runs on the remaining cases.
A survivor is then compared on every development case exactly like any other candidate.
"""
import asyncio
import math

from .pipeline import OPS, validate_pipeline
from .reliability import is_ready, readiness, run_score
from .sandbox import verify_new_code
from .trial import LOCKED, case_cost, final_reserve, left, locked

FRONTIER_LIMIT = 4
MAX_ALTERNATIVES = 4
_STRUCTURES = {"split", "merge", "reorder", "branch", "map", "ensemble", "code", "rewire", "other"}
_REPAIR_ROUTES = {"change", "defer", "restructure"}


def redesign_config(manifest):
    """`redesign: false` disables the stage; `on_stagnation: false` keeps only router requests."""
    raw = manifest.get("redesign", True)
    if raw is False:
        return None
    if raw is True:
        raw = {}
    if (not isinstance(raw, dict) or set(raw) - {"on_stagnation", "candidates"}
            or type(raw.get("on_stagnation", True)) is not bool
            or type(raw.get("candidates", 2)) is not int or not 1 <= raw.get("candidates", 2) <= MAX_ALTERNATIVES):
        raise ValueError("redesign must be a boolean or {\"on_stagnation\": boolean, "
                         f"\"candidates\": 1..{MAX_ALTERNATIVES}}}")
    return {"on_stagnation": raw.get("on_stagnation", True), "candidates": raw.get("candidates", 2)}


def restructure_request(route):
    """Validate the router's structural hypothesis. The case itself produces no candidate."""
    kind = route.get("structure")
    if kind not in _STRUCTURES:
        raise ValueError(f"restructure needs structure: one of {', '.join(sorted(_STRUCTURES))}")
    text = route.get("structure_change")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("restructure needs a structure_change description")
    return {"structure": kind, "structure_change": text.strip(), "ids": list(route.get("ids", [])),
            "hypothesis": route["hypothesis"], "falsifier": route["falsifier"], "reason": route["reason"]}


def _scores(runs):
    return {key: score for key, run in runs.items() if (score := run_score(run)) is not None}


def partial_winners(base_runs, arms, *, exclude=()):
    """Arms that beat the baseline on a case yet cannot be selected. Each is best somewhere."""
    base = _scores(base_runs)
    rows = []
    for key, arm in arms.items():
        if key in exclude or arm.get("comparison", {}).get("eligible"):
            continue
        scores = _scores(arm["runs"])
        wins = sorted(case for case, score in scores.items() if case in base and score > base[case])
        if wins:
            losses = sorted(case for case, score in base.items() if case not in scores or scores[case] < score)
            rows.append({"id": key, "pipeline": arm["pipeline"], "scores": scores, "wins": wins, "losses": losses})
    return rows


def update_frontier(previous, chosen_runs, arms, *, selected, round_number, rubric_version):
    """Keep non-dominated partial winners relative to the pipeline the round selected."""
    pool = {}
    for row in previous or []:
        if row["rubric_version"] == rubric_version and row["id"] != selected:
            pool[row["id"]] = {"pipeline": row["pipeline"], "runs": {k: {"grade": {"score": v}}
                                                                     for k, v in row["scores"].items()},
                               "round": row["round"]}
    for key, arm in arms.items():
        if key != selected:
            pool[key] = {**arm, "comparison": {}, "round": round_number}
    rows = [{**row, "round": pool[row["id"]]["round"], "rubric_version": rubric_version}
            for row in partial_winners(chosen_runs, pool)]
    kept = []
    for row in sorted(rows, key=lambda r: (-len(r["wins"]), len(r["losses"]), -r["round"], r["id"])):
        # A member whose every case score is matched by a kept member adds nothing to combine.
        if not any(all(other["scores"].get(case, float("-inf")) >= score for case, score in row["scores"].items())
                   and set(row["wins"]) <= set(other["wins"]) for other in kept):
            kept.append(row)
    return kept[:FRONTIER_LIMIT]


def redesign_evidence(cp, active_ids, config):
    """Decide whether this round warrants a redesign and collect what the designer may see."""
    requests = [{"case_id": row["case_id"], **row["restructure_request"]}
                for row in cp["cases"] if "restructure_request" in row]
    eligible = any(arm["comparison"]["eligible"] for arm in cp["candidates"].values())
    blocked = []
    for row in cp["cases"]:
        key = row["case_id"]
        confirmed = [item for item in row.get("items", [])
                     if item.get("validity", {}).get("status") == "confirmed"]
        if key not in active_ids or not confirmed or row.get("route") not in _REPAIR_ROUTES:
            continue
        candidate = cp["candidates"].get((row.get("repair_origin") or {}).get("candidate_id"))
        if row.get("candidate") is not None and candidate and candidate["comparison"]["eligible"]:
            continue
        run = cp["runs"][key]
        grade = run.get("grade", {})
        blocked.append({
            "case_id": key, "input": cp["case_inputs"][key], "actual_output": run.get("output"),
            "grade": {"score": grade.get("score"), "violations": grade.get("violations", []),
                      "readiness": readiness(grade) if grade.get("score") is not None else "unscorable"},
            "route": row["route"], "repair_outcome": row.get("repair_outcome"),
            "findings": [{"id": item["id"], "claim": item.get("claim"), "step": item.get("step"),
                          "need": item.get("need"), "feasibility": item.get("feasibility", {}).get("status"),
                          "disposition": item.get("reason")} for item in confirmed[:5]],
        })
    winners = partial_winners(cp["runs"], cp["candidates"])
    known = {row["id"] for row in winners}
    winners.extend(row for row in cp.get("frontier", [])
                   if row["id"] not in known and row["rubric_version"] == cp["spec"].get("rubric_version", 1)
                   and any(row["scores"].get(case, float("-inf")) > score
                           for case, score in _scores(cp["runs"]).items()))
    stagnant = config["on_stagnation"] and not eligible and bool(blocked or winners)
    trigger = "router_request" if requests else "stagnation" if stagnant else None
    return trigger, {"requests": requests, "failures": blocked[:4],
                     "partial_winners": [{"pipeline": row["pipeline"], "improved_cases": row["wins"],
                                          "regressed_cases": row["losses"]} for row in winners[:FRONTIER_LIMIT]]}


def prior_redesigns(cp):
    rows = []
    for rd in cp["rounds"]:
        report = rd.get("redesign") or {}
        for trial in report.get("trials", []):
            rows.append({"round": rd["round"], "pipeline": trial["pipeline"], "reason": trial.get("reason"),
                         "outcome": "selected" if rd.get("selected") == trial["pipeline_id"] else trial["outcome"]})
    return rows


def _alternatives(proposal, width):
    """Accept one pipeline or a list of alternatives. None means the designer declined."""
    if not isinstance(proposal, dict) or not isinstance(proposal.get("reason"), str) or not proposal["reason"].strip():
        raise ValueError("A redesign proposal needs a reason")
    rows = proposal.get("candidates")
    if rows is None:
        if proposal.get("pipeline") is None:
            return None
        rows = [proposal]
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("candidates must be a nonempty list of pipeline proposals")
    return [{**row, "reason": row.get("reason") or proposal["reason"]} for row in rows[:width]]


async def _check_alternative(row, current, seen):
    plan = row.get("pipeline")
    validate_pipeline(plan)
    if plan == current:
        raise ValueError("The redesign repeats the current pipeline")
    if any(plan == other for other in seen):
        raise ValueError("The redesign repeats another alternative")
    await verify_new_code(current, plan)
    changes = row.get("changes")
    if (not isinstance(changes, list) or not changes or any(not isinstance(c, str) or not c.strip() for c in changes)
            or not isinstance(row.get("check"), str) or not row["check"].strip()):
        raise ValueError("A redesign proposal needs changes and a check")


async def redesign_candidate(call, cp, manifest, active, evaluate, digest, comparison, *, experience=()):
    """Return (report, new arms). A failed or declined redesign leaves the candidates unchanged."""
    config = redesign_config(manifest)
    spec = cp["spec"]
    if config is None:
        return {"status": "disabled"}, {}
    if locked(cp):
        return LOCKED, {}
    inputs = {case["id"]: case["input"] for case in active}
    trigger, evidence = redesign_evidence({**cp, "case_inputs": inputs}, set(inputs), config)
    if trigger is None:
        return {"status": "skipped", "reason": "No structural request and the item repairs remain selectable."}, {}
    report = {"status": "withheld", "trigger": trigger}
    # A redesign may add a model step, so each case is budgeted for one more call than it costs now.
    per_case = case_cost(spec, cp["pipeline"], spare=1, floor=1)
    reserve = final_reserve(manifest, per_case)
    per_trial = len(active) * per_case

    def affordable(extra=0):
        remaining = left(call, reserve=reserve)
        return MAX_ALTERNATIVES if remaining is None else (remaining - 1 - extra) // per_trial

    limit = min(config["candidates"], affordable())
    if limit < 1:
        return {**report, "status": "skipped",
                "reason": "Insufficient remaining requests for a redesign trial and final verification."}, {}
    payload = {"mode": "redesign", "spec": spec, "pipeline": cp["pipeline"], "trigger": trigger, **evidence,
               "prior_redesigns": prior_redesigns(cp), "max_candidates": limit,
               "allowed_operation_ids": sorted(OPS), **({"experience": list(experience)} if experience else {})}
    try:
        rejection = None
        for attempt in range(2):
            proposal = await call("R7", {**payload, **({"rejected_proposal": rejection} if rejection else {})})
            rows = _alternatives(proposal, limit)
            report.update(reason=proposal["reason"])
            if rows is None:
                return {**report, "status": "declined"}, {}
            valid, rejected = [], []
            for row in rows:
                try:
                    await _check_alternative(row, cp["pipeline"], [v["pipeline"] for v in valid])
                    valid.append(row)
                except ValueError as error:
                    rejected.append({"reason": str(error), "pipeline": row.get("pipeline")})
            if rejected:
                report["rejected_proposal"] = rejection = {**rejected[0], "others": rejected[1:]}
            if valid:
                break
            if attempt or affordable(1) < 1:
                raise ValueError(rejected[0]["reason"])
        trials = []
        for row in valid[:max(affordable(), 1)]:
            key = digest(row["pipeline"])
            trials.append({"pipeline": row["pipeline"], "pipeline_id": key, "changes": row["changes"],
                           "check": row["check"], "reason": row["reason"],
                           "outcome": "already_compared" if key in cp["candidates"] else "pending"})
        racing = [trial for trial in trials if trial["outcome"] == "pending"]
        base = {case["id"]: cp["runs"][case["id"]] for case in active}
        focus = [case for case in active if not is_ready(base[case["id"]])]
        rest = [case for case in active if case not in focus]
        partial = {}
        if len(racing) > 1 and focus and rest:
            # Race on the unsolved cases first, so a weak alternative never spends calls on the controls.
            first = await asyncio.gather(*(evaluate(call, spec, trial["pipeline"], focus) for trial in racing))
            if any("error" in run for runs in first for run in runs.values()):
                # A run whose request was lost eliminates its alternative without a verdict on it.
                report["incomplete"] = True
            focus_base = {case["id"]: base[case["id"]] for case in focus}
            ranked = []
            for trial, runs in zip(racing, first):
                result = comparison(focus_base, runs)
                pairs = result["pairs"].values()
                gain = result["mean_gain"]
                trial["focus"] = {"mean_gain": gain, "cases": sorted(focus_base)}
                harmed = any(p.get("delta", 0) < 0 or p.get("new_violations") for p in pairs)
                if gain is None or gain <= 0 or harmed:
                    trial["outcome"] = "eliminated_on_unsolved_cases"
                else:
                    ranked.append((gain, trial, runs))
            ranked.sort(key=lambda item: -item[0])
            keep = math.ceil(len(racing) / 2)
            for _, trial, _ in ranked[keep:]:
                trial["outcome"] = "eliminated_on_unsolved_cases"
            partial = {trial["pipeline_id"]: runs for _, trial, runs in ranked[:keep]}
            racing = [trial for _, trial, _ in ranked[:keep]]
        arms = {}
        for trial in racing:
            seen = partial.get(trial["pipeline_id"])
            rest_runs = await evaluate(call, spec, trial["pipeline"], rest if seen is not None else active)
            merged = {**(seen or {}), **rest_runs}
            runs = {case["id"]: merged[case["id"]] for case in active}
            arm = {"pipeline": trial["pipeline"], "runs": runs, "comparison": comparison(base, runs)}
            trial["outcome"] = "eligible" if arm["comparison"]["eligible"] else "not_eligible"
            arms[trial["pipeline_id"]] = arm
        report["trials"] = trials
        if not arms:
            status = "already_compared" if all(t["outcome"] == "already_compared" for t in trials) else "eliminated"
            best = trials[0]
        else:
            status = "compared"
            best = max((t for t in trials if t["pipeline_id"] in arms),
                       key=lambda t: (t["outcome"] == "eligible", arms[t["pipeline_id"]]["comparison"]["mean_gain"] or 0))
        report.update({key: best[key] for key in ("pipeline", "pipeline_id", "changes", "check", "outcome")})
        return {**report, "status": status}, arms
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        # A request that never completed (or a reply that could not be used at all) is no declined or rejected redesign.
        return {**report, "reason": str(error), **({"incomplete": True} if isinstance(error, (RuntimeError, OSError)) else {})}, {}
