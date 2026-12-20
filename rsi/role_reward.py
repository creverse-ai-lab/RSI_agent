"""Finite discrete role search with a local reward aligned to paired system outcomes."""
import math

from .search_policy import EFFORT_ORDER, MIN_COST_SAVING


def _features(row, probe_ids):
    if not row or not row["complete"]:
        return None
    outcomes = row["outcomes"]
    if [item["case_id"] for item in outcomes] != probe_ids:
        return None
    if any(item["status"] not in ("correct", "wrong") for item in outcomes):
        return None
    return [int(item["status"] == "correct") for item in outcomes]


def _repeat_keys(row, repeats):
    """Require the same locally graded cases exactly once in every repeat."""
    if not row["complete"] or not row["outcomes"]:
        return []
    keys = [(o.get("repeat"), o["case_id"]) for o in row["outcomes"]]
    cases = [case for run, case in keys if run == 1]
    if not cases or len(cases) != len(set(cases)):
        return []
    expected = [(run, case) for run in range(1, repeats + 1) for case in cases]
    return keys if keys == expected else []


def _perfect(role, result):
    return (result["valid"] and not result["release_blocked"] and result["called"].get(role, 0) > 0
            and bool(result["scores"]) and all(value == 1 for value in result["scores"].values()))


def _efficiency_basis(candidate, champion, local):
    """Only consider the repeatedly perfect local winner for a quality-neutral change."""
    cfg, start = candidate["parameters"], champion["parameters"]
    if cfg != local or not candidate["features"] or not all(candidate["features"]):
        return None
    if cfg["max_output_tokens"] != start["max_output_tokens"]:
        return None
    if (cfg["model"] == start["model"] and
            EFFORT_ORDER.index(cfg["reasoning_effort"]) < EFFORT_ORDER.index(start["reasoning_effort"])):
        return "validated_lower_effort"
    if cfg["reasoning_effort"] == start["reasoning_effort"]:
        # List prices leave out cache hits, which differ between runs; a smaller saving is within that variation.
        before, after = champion.get("mean_usd_list"), candidate.get("mean_usd_list")
        if before is not None and after is not None and after <= before * (1 - MIN_COST_SAVING):
            return "validated_lower_estimated_cost"
    return None


def _pair(role, before, after):
    """Decisions require measurements from the same cases with both profiles exercised."""
    if not before["valid"] or not after["valid"]:
        return None, "invalid_validation"
    a, b = before["scores"], after["scores"]
    if not a or a.keys() != b.keys() or any(value not in (0, 1) for value in [*a.values(), *b.values()]):
        return None, "incomplete_pairs"
    if before["called"].get(role, 0) <= 0 or after["called"].get(role, 0) <= 0:
        return None, "role_unexercised"
    return [b[key] - a[key] for key in a], None


def _decision(role, before, after):
    changes, reason = _pair(role, before, after)
    if changes is None:
        return reason
    if after["release_blocked"] and (
        not before["release_blocked"] or set(after["reasons"]) - set(before["reasons"])
    ):
        return "new_release_blocker"
    if any(delta < 0 for delta in changes):
        return "case_regression"
    return "quality_gain" if sum(changes) > 0 else "no_quality_gain"


def _learn(role, weights, earlier, current, prefs):
    for other in earlier:
        changes, _ = _pair(role, other["result"], current["result"])
        if changes is None or sum(changes) == 0:
            continue
        if current["result"]["release_blocked"] != other["result"]["release_blocked"]:
            # A preference from accuracy alone could reward a blocked pipeline.
            continue
        if current["features"] is None or other["features"] is None:
            continue
        better, worse = (current, other) if sum(changes) > 0 else (other, current)
        delta = [p - n for p, n in zip(better["features"], worse["features"])]
        margin = sum(w * d for w, d in zip(weights, delta))
        # One online negative-log-sigmoid gradient step per independent profile pair.
        rate = 1.0 / (1.0 + math.exp(min(margin, 700)))
        for i, d in enumerate(delta):
            weights[i] += rate * d
        prefs.append({"preferred": better["parameters"], "other": worse["parameters"],
                      "preferred_correct": sum(better["result"]["scores"].values()),
                      "other_correct": sum(worse["result"]["scores"].values()),
                      "cases": len(changes), "gradient_applied": any(delta)})


async def align_roles(report, incumbent, evaluate, attempts_per_role):
    """Select a measured single-role improvement and record its downstream comparison."""
    if type(attempts_per_role) is not int or attempts_per_role < 1:
        raise ValueError("attempts_per_role must be a positive integer")
    working = dict(incumbent)
    progressive = report.get("strategy") == "progressive"
    repeats = report.get("repeats")
    if progressive and (type(repeats) is not int or repeats < 2):
        raise ValueError("Progressive validation requires at least two local repeats")
    alignment, choices = {}, {}
    for role, rows in report["trials"].items():
        start = working[role]
        local = report["role_parameters"].get(role)
        probe_ids = [v["case_id"] for v in rows[0]["outcomes"]] if rows else []
        if progressive:
            keys = max((_repeat_keys(row, repeats) for row in rows), key=len, default=[])
            probe_ids = [case for _, case in keys]
        weights = [1 / len(probe_ids) for _ in probe_ids]
        options = []
        excluded = []
        incumbent_features = None
        incumbent_cost = {"mean_usd_upper": None, "mean_usd_list": None}
        for row in rows:
            cfg = row["parameters"]
            features = _features(row, probe_ids)
            if progressive and (not keys or _repeat_keys(row, repeats) != keys):
                features = None
            if cfg == start:
                incumbent_features = features
                if features:
                    incumbent_cost = {key: row.get(key) for key in incumbent_cost}
            elif features is not None and row["correct"] > 0:
                options.append({"parameters": cfg, "features": features, "mean_usd_upper": row.get("mean_usd_upper"),
                                "mean_usd_list": row.get("mean_usd_list")})
            else:
                excluded.append(cfg)
        info = {"incumbent": start, "local_winner": local, "probe_ids": probe_ids,
                "initial_weights": list(weights), "comparisons": [], "preferences": [],
                "excluded": excluded}
        if options:
            champion = {"parameters": start, "features": incumbent_features, **incumbent_cost,
                        "result": await evaluate(dict(working))}
            observations = [champion]
            if not champion["result"]["valid"]:
                # Every comparison with an invalid incumbent trial is invalid_validation, so none is bought.
                info["stop_reason"] = "invalid_incumbent_validation"
        selection_basis = "keep_incumbent"
        for _ in range(min(attempts_per_role, len(options)) if "stop_reason" not in info else 0):
            def rank(option):
                reward = sum(w * f for w, f in zip(weights, option["features"]))
                return reward, option["parameters"] == local

            chosen = max(options, key=rank)
            if progressive and _perfect(role, champion["result"]):
                # A perfect validation leaves no quality gain to find, so only a cheaper option could still be accepted.
                info["ceiling_evidence"] = {"parameters": champion["parameters"], "validation": champion["result"]}
                local_ceiling = bool(champion["features"]) and all(champion["features"])
                if local_ceiling:
                    info["ceiling_evidence"].update(local_repeats=repeats, local_correct=len(probe_ids))
                cheaper = next((o for o in options if _efficiency_basis(o, champion, local)), None)
                if cheaper is None:
                    info["stop_reason"] = "confirmed_perfect_accuracy" if local_ceiling else "validation_ceiling"
                    break
                chosen = cheaper
            options.remove(chosen)
            candidate = chosen["parameters"]
            result = await evaluate({**working, role: candidate})
            basis = _decision(role, champion["result"], result)
            accepted = basis == "quality_gain"
            if (progressive and basis == "no_quality_gain" and _perfect(role, champion["result"])
                    and _perfect(role, result)):
                efficiency = _efficiency_basis(chosen, champion, local)
                if efficiency:
                    basis, accepted = efficiency, True
            info["comparisons"].append({
                "candidate": candidate, "against": champion["parameters"], "predicted_local_reward": rank(chosen)[0],
                "before": champion["result"], "after": result, "basis": basis, "accepted": accepted,
            })
            current = {**chosen, "result": result}
            _learn(role, weights, observations, current, info["preferences"])
            observations.append(current)
            if accepted:
                working[role] = candidate
                champion = current
                selection_basis = "end_to_end_gain" if basis == "quality_gain" else basis
        if progressive and options:
            info.setdefault("stop_reason", "trial_limit")
        info.update(selected=working[role], weights=weights,
                    untested=[v["parameters"] for v in options],
                    rejected=[pair["candidate"] for pair in info["comparisons"] if not pair["accepted"]])
        alignment[role] = info
        choices[role] = {"basis": selection_basis,
                         "local_winner": local, "tested": len(info["comparisons"])}
    return {**report, "local_role_search": report, "role_parameters": {r: working[r] for r in alignment},
            "selection": choices,
            "alignment": {"method": "pairwise_logistic_discrete_search", "attempts_per_role": attempts_per_role,
                          "roles": alignment}}
