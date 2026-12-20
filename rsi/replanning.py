"""Try one independently reviewed alternative when a confirmed repair is blocked."""
from copy import deepcopy

from .model import BudgetExceeded
from .pipeline import OPS, dependencies, structure_locked
from .preservation import merge_preservation, path_identities, path_identity, reviewed_preservation


def repair_step_id(item):
    """Effective edit target, including older findings without a separate repair plan."""
    plan = item.get("repair_plan") or {}
    return plan.get("wiring", {}).get("step") or plan.get("step") or item.get("step")


def checked_wiring(pipeline, wiring, *, allow_same=False):
    if not isinstance(wiring, dict) or set(wiring) != {"step", "sources", "op"}:
        raise ValueError("wiring must name exactly one consumer, operation and its runtime sources")
    name, sources, op = wiring["step"], wiring["sources"], wiring["op"]
    steps = pipeline["steps"]
    ids = [step["id"] for step in steps]
    if not isinstance(name, str) or not name.strip() or name == "input" or not isinstance(op, str) or op not in OPS:
        raise ValueError("Invalid consumer or undeclared operation")
    index = ids.index(name) if name in ids else len(ids)
    if (not isinstance(sources, list) or not sources or not all(isinstance(s, str) for s in sources)
            or len(set(sources)) != len(sources) or not set(sources) <= {"input", *ids[:index]}):
        raise ValueError("Wiring requires distinct earlier runtime sources")
    if index == len(ids) and len(ids) >= 12:
        raise ValueError("The pipeline already uses all 12 steps")
    if op in {"select", "strip", "replace", "expr"} and len(sources) != 1:
        raise ValueError("The proposed operation requires one source")
    if index < len(ids) and not allow_same and sources == steps[index]["sources"] and op == steps[index]["op"]:
        raise ValueError("The replacement repeats the blocked topology without revising a preservation condition")
    if index < len(ids):
        ancestors = {ids[-1]}
        for step in reversed(steps[index + 1:]):
            if step["id"] in ancestors:
                ancestors.update(dependencies(step))
        if name not in ancestors:
            raise ValueError("The proposed consumer cannot affect the pipeline output")
    return index


def check_replanned_patch(before, after, plan):
    wiring = plan["wiring"]
    index = checked_wiring(before, wiring, allow_same=bool(plan.get("release_paths") or plan.get("instruction_only")))
    base, steps = before["steps"], after["steps"]
    append = index == len(base)
    if len(steps) != len(base) + int(append) or steps[:index] != base[:index] or steps[index+1:] != base[index+1:]:
        raise ValueError("The patch changes steps outside the reviewed replacement")
    step = steps[index]
    if (step["id"] != wiring["step"] or step["op"] != wiring["op"] or step["sources"] != wiring["sources"]
            or step.get("parameters") != (base[index].get("parameters") if not append and step["op"] == "llm" else None)):
        raise ValueError("Patch does not implement the independently reviewed wiring")


async def alternative_route(call, spec, case, pipeline, run, item, route, contract, prior_rules, blocker,
                            *, verified_items=(), reserve=0):
    # Normal proposal parsing, scope checks and R5 prerequisite semantics also apply to a replan.
    from .cases import blind_allegation, execution_evidence, operational_prerequisites, read_item_plan, required_text, verdict
    if ("replanning" in item or item.get("validity", {}).get("status") != "confirmed"
            or item.get("plan_review", {}).get("status") != "aligned" or item["repair_plan"].get("duplicate_of")):
        return None
    log = item["replanning"] = {"blocker": deepcopy(blocker), "original_plan": item["repair_plan"],
                                "original_review": item["plan_review"], "original_feasibility": item["feasibility"]}
    remaining = getattr(call, "remaining", None)
    try:
        if isinstance(remaining, int) and remaining < 5 + reserve:
            raise BudgetExceeded("Too few requests for replanning, scope review, R5, patch and audit")
        response = await call("R6", {"mode": "replan_blocked_item", "guide": spec["guide"],
                              "id": item["id"], "finding": blind_allegation(item, case, run).get("claim", item["step"]),
                              "blocked_plan": item["repair_plan"],
                              "blocker": blocker, "pipeline": pipeline, "input": case["input"],
                              "actual": execution_evidence(run), "current_preserve": contract["preserve"],
                              "prior_preserve": prior_rules, "verified_items": list(verified_items),
                              "pipeline_form": spec.get("pipeline_form", "free"), "allowed_operation_ids": sorted(OPS)})
        if not isinstance(response, dict):
            raise ValueError("R6 must return a replacement decision")
        if response.get("decision") == "defer":
            log.update(status="deferred", reason=required_text(response, "reason"))
            return None
        if response.get("decision") != "test":
            raise ValueError("R6 must propose a test or explain a deferral")
        raw = response["plan"]
        ids = {s["id"] for s in pipeline["steps"]}
        plan = read_item_plan(raw, item["id"], item, ids, pipeline, {item["id"]})
        if plan.get("duplicate_of") or plan.get("existing_tool"):
            raise ValueError("A replacement requires a dedicated, reviewed patch")
        release = raw.get("release_paths", [])
        released = path_identities(release, steps=ids)
        wiring = raw["wiring"]
        # Validate the wiring before distinguishing a structural edit from a prompt-only redirect.
        index = checked_wiring(pipeline, wiring, allow_same=True)
        target = pipeline["steps"][index] if index < len(ids) else None
        same_wiring = target is not None and wiring["op"] == target["op"] and wiring["sources"] == target["sources"]
        redirect = same_wiring and target["op"] == "llm" and target["id"] != repair_step_id(item)
        if structure_locked(spec) and not (redirect or (release and same_wiring)):
            raise ValueError("Replanning must preserve the locked pipeline structure")
        if redirect:
            plan.update(step=target["id"], instruction_only=True)
        if same_wiring and not (release or redirect):
            raise ValueError("The replacement repeats the blocked plan on the same step")
        plan.update(wiring=wiring, release_paths=release)
        if (index == len(ids)) != bool(plan.get("new_component_role")):
            raise ValueError("Authorize a new component exactly when proposing an append")
        log["proposed_plan"] = plan
        request = {"id": item["id"], "finding": {"step": item["step"], "claim": item["claim"]},
                   "plan": plan, "current_preserve": contract["preserve"], "prior_preserve": prior_rules,
                   "verified_items": list(verified_items)}
        reviewed = await call("PLAN_REVIEW", {"guide": spec["guide"], "items": [request]})
        review, = reviewed["items"]
        log["scope_review"] = review
        if review["id"] != item["id"] or review["status"] != "aligned" or not required_text(review, "reason"):
            raise ValueError("Independent review did not align the replacement with the guide and finding")
        reviewed_preservation(contract["preserve"], release, review, item["id"], prior_rules)
        values = {"input": case["input"], **{r["id"]: r["output"] for r in run["trace"]
                                             if "output" in r and "error" not in r}}
        if any(source not in values for source in wiring["sources"]):
            raise ValueError("Proposed runtime source has no observed value")
        feasible = await verdict(call, "R5", {
            "mode": "trial_feasibility", "repair_step": wiring["step"], "wiring": wiring,
            "source_values": {source: values[source] for source in wiring["sources"]},
            "experiment": plan["action"], "expected_behavior": plan["expected_behavior"],
            "inspect_prerequisites": True, "allowed_operation_ids": [wiring["op"]]},
            {"possible", "unknown", "impossible"}, operational_prerequisites)
        log["feasibility"] = feasible
        if (feasible["status"] != "possible" or feasible["prerequisites"]["operation"] != wiring["op"]
                or feasible["prerequisites"]["operation_status"] != "available"):
            raise ValueError(f"Replacement prerequisites not established: {feasible['reason']}")
        log["status"] = "authorized"
        item.update(repair_plan=plan, plan_review=review, feasibility=feasible)
        fresh = {**route, "route": "change", "ids": [item["id"]], "reviewed_plan": plan,
                 "hypothesis": plan["action"], "expected_behavior": plan["expected_behavior"],
                 "falsifier": plan["falsifier"], "reason": review["reason"],
                 "component_roles": {} if index == len(ids) else {wiring["step"]: plan["action"]},
                 "preserve": merge_preservation([r for r in route.get("preserve", [])
                                                 if path_identity(r) not in released],
                                                plan.get("preserve", []))}
        fresh.pop("existing_tools", None)
        fresh.pop("new_component_role", None)
        if plan.get("new_component_role"):
            fresh["new_component_role"] = plan["new_component_role"]
        return fresh
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
        log.update(status="withheld", reason=str(error))
        # A request that did not complete is no refusal of the replacement; a reply that fails its checks is.
        if isinstance(error, (RuntimeError, OSError)) or log.get("feasibility", {}).get("incomplete"):
            log["incomplete"] = True
        return None
