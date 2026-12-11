"""Compose observed repairs across rounds; only replay edits that passed their local audit."""
from copy import deepcopy

from .cases import verify_diagnostic_candidate
from .pipeline import dependencies, validate_pipeline
from .reliability import same_output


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


def composition_sources(cp):
    """Keep the original output and audit contract locally; send only development evidence."""
    sources = {}
    version = cp["spec"].get("rubric_version", 1)
    rounds = [*cp["rounds"], {"round": len(cp["rounds"]) + 1, "cases": cp["cases"],
                              "candidates": cp["candidates"]}]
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
            key = f"{rd['round']}/{row['case_id']}"
            sources[key] = {**origin, "case": row, "candidate": arm["pipeline"],
                            "evidence": {"round": rd["round"], "case_id": row["case_id"],
                                         "intervention": row["intervention"], "origin_result": pair,
                                         "regressions": [k for k, p in comp["pairs"].items()
                                                         if p.get("delta", 0) < 0 or p.get("new_violations")
                                                         or p.get("readiness_regressed")]}}
    return sources


def compose_plan(current, sources):
    """Merge every measured repair that combines without a conflicting change, largest measured gain first.

    Which repairs to combine is decided here, not by a model: each source already passed its own audit and
    improved its own case, and the merged plan is measured and audited again like any other candidate.
    """
    def gain(key):
        return sources[key]["evidence"].get("origin_result", {}).get("delta") or 0
    keys, plan = [], None
    for key in sorted(sources, key=lambda k: (-gain(k), k)):
        try:
            merged = merge_repairs(current, [sources[k] for k in [*keys, key]])
        except ValueError:
            continue
        keys, plan = [*keys, key], merged
    return keys, plan


async def compose_candidate(call, cp, dev, evaluate, review_repair, digest, comparison, *, regression_checks=()):
    sources = composition_sources(cp)
    current_round = len(cp["rounds"]) + 1
    distinct = {s["candidate_id"] for s in sources.values()}
    if len(distinct) < 2 or not any(s["evidence"]["round"] == current_round for s in sources.values()):
        return {"status": "skipped", "reason": "No new combination of measured repairs."}, {}
    report = {"status": "withheld"}
    try:
        keys, plan = compose_plan(cp["pipeline"], sources)
        chosen = [sources[k] for k in keys]
        report.update(action="merge", sources=keys,
                      reason="Merged every measured repair that combines without a conflicting change.")
        if len({s["candidate_id"] for s in chosen}) < 2:
            return {**report, "status": "kept",
                    "reason": "The measured repairs conflict with each other or come from one candidate."}, {}
        key = digest(plan)
        if plan == cp["pipeline"] or key in cp["candidates"]:
            return {**report, "status": "already_compared", "pipeline_id": key}, {}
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
            audit = await review_repair(call, cp["spec"], cases[case_id], source["parent"], plan,
                                        source["before_output"], run["output"], row,
                                        after_trace=run.get("trace", ()),
                                        **({"regression_checks": regression_checks} if regression_checks else {}))
            audits[source_id] = audit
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
