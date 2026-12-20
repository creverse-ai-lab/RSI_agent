"""Compose observed repairs across rounds; only replay edits that passed their local audit."""
from copy import deepcopy
from pathlib import Path

from .cases import check_preservation, verify_diagnostic_candidate
from .pipeline import dependencies, validate_pipeline
from .preservation import reviewed_preservation
from .reliability import is_ready, same_output
from .sandbox import CodeStepError, run_policy
from .trial import case_cost

# v2's replaceable composition code: which measured repairs are merged, in which order, and how the result is audited.
# "separate" shows each auditor only its own repair's contract. "joint" also names every other approved change and its
# origin. Merging, execution, diagnostics, protected paths and R8 stay fixed, and any of them still rejects the result.
AUDITS = ("separate", "joint")
COMPOSITION_POLICY = (Path(__file__).parent / "policies/composition.py").read_text(encoding="utf-8")


def merge_repairs(current, sources):
    """Three-way merge by step ID. Two conflicting changes require another experiment."""
    steps = deepcopy(current["steps"])
    required_steps = set()
    for source in sources:
        parent = source["parent"]["steps"]
        child = source["candidate"]["steps"]
        old = {s["id"]: s for s in parent}
        new = {s["id"]: s for s in child}
        required_steps.update(key for key, step in new.items() if old.get(key) != step)
        if [s["id"] for s in parent if s["id"] in new] != [s["id"] for s in child if s["id"] in old]:
            raise ValueError("Cannot compose reordered steps automatically")
        for key, before in old.items():
            after = new.get(key)
            if before == after:
                continue
            index = next((i for i, step in enumerate(steps) if step["id"] == key), None)
            actual = steps[index] if index is not None else None
            if actual == after:
                continue
            if actual != before:
                raise ValueError(f"Conflicting changes to step {key}")
            if after is None:
                steps.pop(index)
            else:
                steps[index] = deepcopy(after)
        for index, step in enumerate(child):
            if step["id"] in old:
                continue
            existing = next((s for s in steps if s["id"] == step["id"]), None)
            if existing == step:
                continue
            if existing is not None:
                raise ValueError(f"Conflicting additions for step {step['id']}")
            # Preserve the child's order relative to surviving parent steps.
            following = {s["id"] for s in child[index + 1:] if s["id"] in old}
            pos = next((i for i, s in enumerate(steps) if s["id"] in following), len(steps))
            steps.insert(pos, deepcopy(step))
    merged = {"steps": steps}
    validate_pipeline(merged)
    reachable = {steps[-1]["id"]}
    for step in reversed(steps):
        if step["id"] in reachable:
            reachable.update(dependencies(step))
    if required_steps - reachable:
        raise ValueError("A composed repair would no longer contribute to the output")
    return merged


def _measured_repairs(rounds, version, *, eligible_only=False):
    """Keep the original output and audit contract locally; send only development evidence."""
    sources = {}
    for rd in rounds:
        for row in rd["cases"]:
            origin = row.get("repair_origin")
            if not origin or not row.get("intervention") or origin["rubric_version"] != version:
                continue
            arm = rd["candidates"].get(origin["candidate_id"])
            if not arm or not row.get("candidate"):
                continue
            comp = arm["comparison"]
            pair = comp["pairs"][row["case_id"]]
            if "delta" not in pair or pair["delta"] < 0 or pair["new_violations"]:
                continue
            if eligible_only and (not comp["eligible"] or row.get("incomplete") or pair["delta"] <= 0
                                  or not is_ready(arm["runs"][row["case_id"]])):
                continue
            key = f"{rd['round']}/{row['case_id']}"
            sources[key] = {**origin, "case": row, "candidate": arm["pipeline"],
                            "evidence": {"round": rd["round"], "case_id": row["case_id"],
                                         "intervention": row["intervention"], "origin_result": pair,
                                         "regressions": [k for k, p in comp["pairs"].items()
                                                         if p.get("delta", 0) < 0 or p.get("new_violations")
                                                         or p.get("readiness_regressed")]}}
    return sources


def composition_sources(cp):
    current = {"round": len(cp["rounds"]) + 1, "cases": cp["cases"], "candidates": cp["candidates"]}
    return _measured_repairs([*cp["rounds"], current], cp["spec"].get("rubric_version", 1))


def carry_repairs(cp, ranked, limit):
    """Avoid rediscovering repairs in the first round after a verified change to composition.

    Only carry inputs to a merge that the adopted policy actually changed on replay. Never
    carry a merged result, a grade or eligibility into the new round.
    """
    state = cp.get("v2", {})
    if cp["rounds"] or cp.get("held_scopes") or not state.get("changes"):
        return {}
    change = state["changes"][-1]
    if (change.get("module") != "composition" or change.get("status") != "adopted"
            or change.get("outcome") != "quality_improved"):
        return {}
    previous = state["phases"][-1]
    if (change["phase"] != previous["phase"] or not previous.get("round_log")
            or change["to_version"] != state["policies"]["composition"]["version"]):
        return {}
    pending = {case["id"] for case in ranked if not is_ready(cp["runs"][case["id"]])}
    if len(pending) < 2:
        return {}
    phase, rounds = previous["phase"], previous["round_log"]
    measured = _measured_repairs(rounds, cp["spec"].get("rubric_version", 1), eligible_only=True)
    cited = {row["incident"]: row["proposed"]["repairs"] for row in change.get("replay", [])
             if row["cited"] and row["changed"]}
    scheduled = {case["id"] for case in ranked[:limit]} & pending
    carry = {}
    for rd in reversed(rounds):
        report = rd.get("composition") or {}
        if report.get("status") != "withheld":
            continue
        for row_id in cited.get(f"phase{phase}.r{rd['round']}.composition", []):
            key = report["policy"]["sources"][row_id]
            source = measured.get(key)
            if not source:
                continue
            case_id = source["case"]["case_id"]
            current = cp["runs"][case_id]
            if (case_id not in scheduled or "error" in current or "execution_error" in current
                    or not same_output(current["output"], source["before_output"])):
                continue
            try:
                merged = merge_repairs(cp["pipeline"], [source])
            except ValueError:
                continue
            if merged != cp["pipeline"]:
                carry[f"p{phase}r{key}"] = {**source, "phase": phase}
                scheduled.remove(case_id)
    # A new composition still needs fresh evidence. If all remaining failures are old, explore as usual.
    return carry if len(carry) < len(pending) else {}


def _gain(source):
    return source["evidence"].get("origin_result", {}).get("delta") or 0


def compose_plan(current, sources, order=None):
    """Merge every measured repair that combines without a conflicting change, largest measured gain first.

    Which repairs to combine is decided here, not by a model: each source already passed its own audit and
    improved its own case, and the merged plan is measured and audited again like any other candidate.
    `order` (v2) names the repairs to try, in order, in place of the default.
    """
    keys, plan = [], None
    for key in order or sorted(sources, key=lambda k: (-_gain(sources[k]), k)):
        try:
            merged = merge_repairs(current, [sources[k] for k in [*keys, key]])
        except ValueError:
            continue
        keys, plan = [*keys, key], merged
    return keys, plan


def audit_plan(current, sources, order, compared, digest):
    """What a composition choice sends to the auditors: (merged keys, plan, why no audit can run or None).

    v2 repeats this on recorded rounds to see what another choice would really have changed.
    """
    keys, plan = compose_plan(current, sources, order)
    if len({sources[key]["candidate_id"] for key in keys}) < 2:
        return keys, plan, "kept"
    if plan == current or digest(plan) in compared:
        return keys, plan, "already_compared"
    return keys, plan, None


def _steps(pipeline):
    return {step["id"]: step for step in pipeline["steps"]}


def composition_rows(current, sources, cases):
    """Describe the measured repairs by code-derived values alone. Returns (rows, {row id: source key})."""
    position = {row["case_id"]: number for number, row in enumerate(cases, 1)}
    candidates = {}
    ids = {key: (f"p{s['phase']}" if "phase" in s else "") + f"r{s['evidence']['round']}c{position[s['case']['case_id']]}"
           for key, s in sorted(sources.items())}

    def conflict(a, b):
        try:
            merge_repairs(current, [sources[a], sources[b]])
        except ValueError:
            return True
        return False

    rows = []
    for key, row_id in ids.items():
        source = sources[key]
        before, after = _steps(source["parent"]), _steps(source["candidate"])
        rows.append({"id": row_id, "round": source["evidence"]["round"], "gain": _gain(source),
                     "candidate": candidates.setdefault(source["candidate_id"], len(candidates) + 1),
                     "regressed_cases": len(source["evidence"].get("regressions", [])),
                     "changed_steps": sum(before.get(k) != after.get(k) for k in before.keys() | after.keys()),
                     "conflicts_with": [ids[other] for other in ids if other != key and conflict(key, other)]})
    return rows, {row_id: key for key, row_id in ids.items()}


async def composition_choice(source, offered):
    choice = await run_policy(source, offered)
    if not isinstance(choice, dict) or set(choice) != {"repairs", "audit"} or choice["audit"] not in AUDITS:
        raise CodeStepError(f"composition code must return repairs and an audit among: {', '.join(AUDITS)}")
    repairs, known = choice["repairs"], {row["id"] for row in offered}
    if (not isinstance(repairs, list) or not repairs or not all(isinstance(key, str) for key in repairs)
            or len(set(repairs)) != len(repairs) or not set(repairs) <= known):
        raise CodeStepError("composition code must return distinct ids of offered repairs")
    return choice


def _verified_items(row):
    ids = [*row["verified_ids"], *row.get("covered_ids", [])] if "verified_ids" in row else row["experiment"]["ids"]
    return [item for item in row["items"] if item["id"] in ids]


def composition_scope(key, chosen, current, plan):
    """Attribute every step that differs from this repair's own parent to the approved change it came from.

    Item IDs restart in every case, so a repair from elsewhere is always named by its source key and item ID.
    """
    before, after, incumbent = _steps(chosen[key]["parent"]), _steps(plan), _steps(current)
    changes = []
    for step in [*after, *(step for step in before if step not in after)]:
        if before.get(step) == after.get(step):
            continue
        origins = [name for name, source in chosen.items() if _steps(source["candidate"]).get(step) == after.get(step)
                   and _steps(source["parent"]).get(step) != after.get(step)]
        if not origins and incumbent.get(step) == after.get(step):
            origins = ["current_pipeline"]
        if not origins:
            raise ValueError(f"No approved repair accounts for the change to step {step}")
        changes.append({"step": step, "before": before.get(step), "after": after.get(step), "origins": origins})
    return {"own_origin": key, "approved_changes": changes,
            "repairs": {name: {"case_id": source["case"]["case_id"], "items": [
                {"id": f"{name}/{item['id']}", "claim": item.get("claim"),
                 "expected_behavior": (item.get("repair_plan") or {}).get("expected_behavior")}
                for item in _verified_items(source["case"])]} for name, source in chosen.items()}}


async def review_releases(call, spec, key, chosen, scope, run):
    """Ask for an independent review when only this repair's own temporary freezes block the combination.

    Returns (the case row to audit, the review record). Anything short of an approval that also passes the
    ownership, evidence and overlap checks of rsi.preservation leaves every freeze in force.
    """
    source = chosen[key]
    row, contract = source["case"], source["case"]["intervention"]
    checks = check_preservation(contract, source["before_output"], run["output"], after_trace=run.get("trace", ()))
    if any("error" in check for check in checks):
        return row, None  # A protected value that cannot be read back is unclear, so its freeze stays.
    blocked = [rule for rule, check in zip(contract["preserve"], checks) if not check["passed"]]
    verified = {item["id"]: item for item in _verified_items(row)}
    owners = {}
    for rule in blocked:
        item = verified.get(rule.get("owner_item"))
        if (item is None or rule.get("source") != "experiment" or "until_item" in rule or "frozen_value" not in rule
                or item.get("plan_review", {}).get("status") != "aligned"):
            return row, None
        owners.setdefault(item["id"], []).append({"step": rule["step"], "path": rule["path"]} if "step" in rule
                                                 else rule["path"])
    if not owners:
        return row, None
    prior = [{**(ref if isinstance(ref, dict) else {"path": ref}), "source": "verified_repair", "owner_item": item["id"]}
             for item in verified.values() for ref in (item.get("repair_plan") or {}).get("output_paths", [])]
    prior.extend(rule for name, other in chosen.items() if name != key
                 for rule in other["case"]["intervention"]["preserve"] if rule.get("source") != "experiment")
    record = {"requested": owners, "status": "kept"}
    try:
        reply = await call("PLAN_REVIEW", {"guide": spec["guide"], "items": [
            {"id": item_id, "finding": {k: verified[item_id].get(k) for k in ("step", "claim")},
             "plan": {**verified[item_id]["repair_plan"], "release_paths": paths}, "composition_scope": scope,
             "current_preserve": contract["preserve"], "prior_preserve": prior,
             "verified_items": [{"id": item["id"], "claim": item.get("claim")} for item in verified.values()]}
            for item_id, paths in owners.items()]})
        record["reviews"] = reply["items"]
        reviews = {review["id"]: review for review in reply["items"]}
        if len(reviews) != len(reply["items"]) or set(reviews) != set(owners):
            raise ValueError("Release review IDs do not match the request")
        rules = contract["preserve"]
        for item_id, paths in owners.items():
            rules = reviewed_preservation(rules, paths, reviews[item_id], item_id, prior)
    except (ValueError, KeyError, TypeError) as error:
        if isinstance(error, RuntimeError):
            raise  # A reply that never arrived complete is a lost request, as a failed connection is.
        return row, {**record, "reason": str(error)}
    contract = {**contract, "preserve": rules}
    if "per_item" in contract:
        contract["per_item"] = {name: {**part, "preserve": [rule for rule in part["preserve"] if rule in rules]}
                                for name, part in contract["per_item"].items()}
    return {**row, "intervention": contract}, {**record, "status": "released"}


async def compose_candidate(call, cp, dev, evaluate, review_repair, digest, comparison, *, regression_checks=(),
                            policy=None, carried=None):
    sources = composition_sources(cp)
    current_round = len(cp["rounds"]) + 1
    fresh = any(s["evidence"]["round"] == current_round for s in sources.values())
    report = {"status": "withheld"}
    if carried:
        # Do not forfeit a merge of the new repairs for lack of one more R8. The caller
        # already reserves final evaluation and the rubric audit. Allow for blind pairs too.
        pairs = 0
        if cp["spec"]["metric"] == "semantic":
            pairs = 2 * (1 + sum(arm["comparison"]["eligible"] for arm in cp["candidates"].values()))
        trial = len(dev) * (case_cost(cp["spec"], cp["pipeline"]) + pairs)
        if not fresh or call.remaining < trial + len(sources) + len(carried):
            report["carry_skipped"] = "no_fresh_repair" if not fresh else "insufficient_budget"
            carried = None
        else:
            report["carried"] = list(carried)
            sources.update(carried)
    distinct = {s["candidate_id"] for s in sources.values()}
    if len(distinct) < 2 or not fresh:
        return {**report, "status": "skipped", "reason": "No new combination of measured repairs."}, {}
    order, joint = None, False
    if policy is not None:
        rows, names = composition_rows(cp["pipeline"], sources, cp["cases"])
        record = report["policy"] = {"offered": rows, "sources": names}
        if carried:
            # Keep the round independently replayable. These pipelines never enter the policy's input.
            record["carried"] = {key: {field: source[field] for field in ("parent", "candidate", "candidate_id")}
                                 for key, source in carried.items()}
        try:
            record["chosen"] = await composition_choice(policy, rows)
        except CodeStepError as error:
            # Only the replacement policy may adopt a prior input. The fallback uses this phase alone.
            local = [row for row in rows if not carried or names[row["id"]] not in carried]
            ranked = sorted(local, key=lambda row: -row["gain"])
            record.update(error=str(error), chosen={"repairs": [row["id"] for row in ranked], "audit": "separate"})
        order, joint = [names[key] for key in record["chosen"]["repairs"]], record["chosen"]["audit"] == "joint"
        report["audit"] = record["chosen"]["audit"]
    try:
        keys, plan, blocked = audit_plan(cp["pipeline"], sources, order, cp["candidates"], digest)
        chosen = [sources[k] for k in keys]
        report.update(action="merge", sources=keys,
                      reason="Merged every measured repair that combines without a conflicting change.")
        if blocked == "kept":
            return {**report, "status": "kept",
                    "reason": "The measured repairs conflict with each other or come from one candidate."}, {}
        key = digest(plan)
        if blocked:
            return {**report, "status": blocked, "pipeline_id": key}, {}
        runs = await evaluate(call, cp["spec"], plan, dev)
        # Keep failed compositions available for the independent selector study.
        report["frozen_outputs"] = {k: run["output"] for k, run in runs.items()
                                    if "output" in run and "execution_error" not in run}
        rejections = {k: run["grade_rejection"] for k, run in runs.items() if "grade_rejection" in run}
        if rejections:
            report["grade_rejections"] = rejections
        cases = {c["id"]: c for c in dev}
        audits = {}
        report.update(pipeline_id=key, audits=audits)
        for source_id, source in zip(keys, chosen):
            case_id = source["case"]["case_id"]
            run = runs[case_id]
            if "error" in run or "execution_error" in run:
                raise ValueError(f"Composition failed on source case {case_id}")
            row = source["case"]
            scope = release = None
            if joint:
                scope = composition_scope(source_id, dict(zip(keys, chosen)), cp["pipeline"], plan)
                row, release = await review_releases(call, cp["spec"], source_id, dict(zip(keys, chosen)), scope, run)
            audit = await review_repair(call, cp["spec"], cases[case_id], source["parent"], plan,
                                        source["before_output"], run["output"], row,
                                        after_trace=run.get("trace", ()),
                                        **({"regression_checks": regression_checks} if regression_checks else {}),
                                        **({"composition_scope": scope} if scope else {}))
            audits[source_id] = audit
            if release:
                audit["preservation_release"] = release
            guards = row.get("diagnostic_guards")
            if guards is None:
                guards = [{"config": row["diagnostic_config"]}] if row.get("candidate_diagnostic") else []
            probe = row.get("probe", {})
            if audit["passed"] and guards and ("output" not in probe or not same_output(run["output"], probe["output"])):
                for guard in guards:
                    check = {"candidate": plan, "probe": run}
                    await verify_diagnostic_candidate(call, guard["config"], cases[case_id],
                                                      {"output": source["before_output"]}, check)
                    evidence = {k: check[k] for k in ("intervention_check", "candidate_diagnostic") if k in check}
                    audit.setdefault("diagnostics", []).append({"item_id": guard.get("item_id"),
                                                               "id": guard["config"]["id"], **evidence})
                    if check["candidate"] is None:
                        audit.update(passed=False, reason=check["reason"])
                        break
        if not all(a["passed"] for a in audits.values()):
            return report, {}
        arm = {"pipeline": plan, "runs": runs, "comparison": comparison(cp["runs"], runs)}
        report.pop("frozen_outputs")  # The accepted arm already owns these outputs.
        return {**report, "status": "compared"}, {key: arm}
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        return {**report, "reason": str(error)}, {}
