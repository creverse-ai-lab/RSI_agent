"""Finite one-coordinate search over the TASK calls in actual candidate pipelines."""
import math

from .model import step_parameters
from .pipeline import llm_calls


def validate_joint_search(config):
    if not isinstance(config, dict) or set(config) != {"profiles", "max_candidates"}:
        raise ValueError("joint_search requires profiles and max_candidates")
    if type(config["max_candidates"]) is not int or config["max_candidates"] <= 0:
        raise ValueError("joint_search.max_candidates must be a positive integer")
    profiles = config["profiles"]
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("joint_search.profiles must be a nonempty list")
    for i, profile in enumerate(profiles):
        step_parameters(profile)
        if profile in profiles[:i]:
            raise ValueError("Duplicate TASK profile in joint_search")


def effective_id(plan, default, digest):
    """An explicitly repeated default has exactly the same inference behavior."""
    return digest({"steps": [{k: v for k, v in step.items() if k != "parameters" or v != default}
                             for step in plan["steps"]]})


def llm_steps(plan):
    return sum(llm_calls(step) for step in plan["steps"])


def profile_variants(parents, profiles, default, seen, limit, digest):
    """Interleave parents, so a second trial can test a repaired prompt with a changed profile."""
    def changed_steps(parent):
        for step_index, step in enumerate(parent["steps"]):
            if step["op"] != "llm":
                continue
            for profile in profiles:
                if profile == step.get("parameters", default):
                    continue
                steps = list(parent["steps"])
                steps[step_index] = {**step, "parameters": profile}
                yield {"steps": steps}, {"parent": digest(parent), "step_id": step["id"], "parameters": profile}

    queues = [changed_steps(parent) for parent in parents]
    seen = set(seen)
    produced = 0
    while queues:
        remaining = []
        for options in queues:
            for plan, origin in options:
                key = digest(plan)
                effective = effective_id(plan, default, digest)
                if effective not in seen:
                    seen.add(effective)
                    origin["effective_id"] = effective
                    yield key, plan, origin
                    produced += 1
                    if produced >= limit:
                        return
                    remaining.append(options)
                    break
        queues = remaining


def inference_cost(runs):
    """Sum matched case inference bounds, including all steps, without imputing missing usage."""
    low = high = 0.0
    for run in runs.values():
        bounds = run.get("usage", {}).get("estimated_cost_range_usd")
        if not isinstance(bounds, dict) or "execution_error" in run or "error" in run:
            return None
        lo, hi = bounds.get("min"), bounds.get("max")
        if any(type(n) not in (int, float) or not math.isfinite(n) for n in (lo, hi)) or not 0 <= lo <= hi:
            return None
        low += lo
        high += hi
    return {"min": low, "max": high} if runs else None


def apply_cost_objective(comparison, base, runs):
    costs = {"baseline": inference_cost(base), "candidate": inference_cost(runs)}
    improvement = (costs["candidate"] is not None and costs["baseline"] is not None
                   and costs["candidate"]["max"] < costs["baseline"]["min"]
                   and not math.isclose(costs["candidate"]["max"], costs["baseline"]["min"], rel_tol=1e-12))
    pairs = comparison["pairs"].values()
    safe = bool(pairs) and all("delta" in row and row["delta"] >= 0 and not row["new_violations"]
                               and not row["readiness_regressed"] for row in pairs)
    gain = comparison["mean_gain"]
    reason = None
    if safe:
        if gain > 0:
            reason = "quality_gain"
        elif {"readiness", "violations", "criteria"} & set(comparison.get("improvements", ())):
            # Equal mean score, but a case became readier, a violation was resolved or more criteria were met.
            reason = "quality_tie_gain"
        elif improvement:
            reason = "lower_measured_cost"
    return {**comparison, "eligible": reason is not None, "selection_basis": reason,
            "inference_cost_usd": costs}


def joint_rank(key, comparison):
    bounds = comparison["inference_cost_usd"]["candidate"]
    return (comparison["mean_gain"], comparison.get("readiness_gain", 0), comparison.get("resolved_violations", 0),
            comparison.get("criteria_gain", 0), -(bounds["max"] if bounds else math.inf), -comparison["task_calls"], key)


def hierarchical_variants(parents, profiles, default, seen, limit, digest, results):
    """Sample each parent, then spend remaining trials on the best observed branch."""
    seen = set(seen)
    queues = {digest(parent): iter(profile_variants([parent], profiles, default, seen, limit, digest))
              for parent in parents}
    samples = {key: [] for key in queues}

    def priority(parent):
        tried = samples[parent]
        if not tried:
            return (True, False, 0, 0, 0)
        evidence = []
        for key in [parent, *tried]:
            if key not in results:   # An audit veto contributes no positive evidence.
                continue
            comp = results[key]["comparison"]
            metrics = comp["candidate_metrics"]
            if metrics["graded"] != metrics["total"] or comp["mean_gain"] is None:
                continue
            bounds = comp["inference_cost_usd"]["candidate"]
            evidence.append((comp["eligible"], comp["mean_gain"], -bounds["max"] if bounds else -math.inf))
        best = max(evidence, default=(False, -math.inf, -math.inf))
        return (False, *best, -len(tried))

    for _ in range(limit):
        while queues:
            parent = max(queues, key=priority)
            for key, plan, origin in queues[parent]:
                if origin["effective_id"] not in seen:
                    seen.add(origin["effective_id"])
                    origin["allocation"] = "explore_parent" if not samples[parent] else "refine_parent"
                    samples[parent].append(key)
                    yield key, plan, origin
                    break
            else:
                del queues[parent]
                continue
            break
        else:
            return
