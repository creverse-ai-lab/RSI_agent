"""Local rewards for pipeline steps, fitted to the final grade.

Earlier trials in a run sometimes differ at exactly one step: the same case reaches that step with the
same inputs, the step returns a different output, every later step is unchanged, and the final grade
moves. Each such pair says which of two outputs of that step the whole task preferred. A reviewer role
writes a small pure function `run(sources, output)` scoring one output from 0 to 1. It is kept only if it
ranks every fitted pair and every held-out pair the same way the final grade did. The router then sees
each step's score on a failing case as a hint about where the output first departs.

An earlier version also screened instruction variants of a step with its reward. Across 500 recorded rounds
and a forced comparison on three model-step tasks that search never ran, so it was removed.
"""
import json

from .reliability import run_score, same_output
from .sandbox import CodeStepError, check_source, run_calls

MIN_PAIRS = 2
MAX_PAIRS = 8
MAX_PAIR_CHARS = 6000


def step_reward_config(manifest):
    """`step_rewards: false` disables fitting. `max_steps` bounds new rewards per round."""
    raw = manifest.get("step_rewards", True)
    if raw is False:
        return None
    if raw is True:
        raw = {}
    if isinstance(raw, dict) and {"search", "variants", "always"} & set(raw):
        raise ValueError("step_rewards no longer searches step variants; remove search, variants and always")
    if not isinstance(raw, dict) or set(raw) - {"max_steps"}:
        raise ValueError("step_rewards must be a boolean or an object with max_steps")
    config = {"max_steps": raw.get("max_steps", 2)}
    if type(config["max_steps"]) is not int or not 1 <= config["max_steps"] <= 6:
        raise ValueError("step_rewards needs max_steps 1..6")
    return config


def _arms(cp):
    arms = [(cp["initial"], cp["initial_dev"]), (cp["pipeline"], cp["runs"])]
    for rd in cp["rounds"]:
        arms.extend((arm["pipeline"], arm["runs"]) for arm in rd["candidates"].values())
    return arms


def preference_pairs(cp):
    """{step id: [{case_id, sources, better, worse}]} from trials that differ at that step alone."""
    seen = {}
    for pipeline, runs in _arms(cp):
        ids = [step["id"] for step in pipeline["steps"]]
        for case_id, run in runs.items():
            score = run_score(run)
            if score is None:
                continue
            for row in run.get("trace", []):
                if "output" not in row or row.get("skipped") or row["id"] not in ids:
                    continue
                suffix = pipeline["steps"][ids.index(row["id"]) + 1:]
                seen.setdefault((row["id"], case_id), []).append((row["inputs"], row["output"], suffix, score))
    pairs = {}
    for (step_id, case_id), rows in seen.items():
        for index, (inputs, output, suffix, score) in enumerate(rows):
            for other_inputs, other_output, other_suffix, other_score in rows[index + 1:]:
                if (score == other_score or suffix != other_suffix or not same_output(inputs, other_inputs)
                        or same_output(output, other_output)):
                    continue
                better, worse = (output, other_output) if score > other_score else (other_output, output)
                pair = {"case_id": case_id, "sources": inputs, "better": better, "worse": worse}
                found = pairs.setdefault(step_id, [])
                if (len(json.dumps(pair, ensure_ascii=False)) <= MAX_PAIR_CHARS and len(found) < MAX_PAIRS
                        and not any(same_output(pair, old) for old in found)):
                    found.append(pair)
    return pairs


async def _values(source, rows):
    """Scores for (sources, output) rows; None where the function failed or left the unit interval."""
    results = await run_calls(source, [[sources, output] for sources, output in rows])
    values = []
    for row in results:
        value = row.get("ok")
        valid = type(value) in (int, float) and 0 <= value <= 1
        values.append(float(value) if valid else None)
    return values


async def agreement(source, pairs):
    """Fraction of pairs where the reward strictly prefers the output the final grade preferred."""
    if not pairs:
        return None
    values = await _values(source, [(p["sources"], p[key]) for p in pairs for key in ("better", "worse")])
    hits = sum(values[i] is not None and values[i + 1] is not None and values[i] > values[i + 1]
               for i in range(0, len(values), 2))
    return hits / len(pairs)


async def learn_step_rewards(call, cp, manifest):
    """Return the rewards to carry forward and a report of what was fitted this round."""
    config = step_reward_config(manifest)
    rewards = dict(cp.get("step_rewards") or {})
    if config is None:
        return {}, {"status": "disabled"}
    current = {step["id"]: step for step in cp["pipeline"]["steps"]}
    rewards = {key: value for key, value in rewards.items() if key in current}
    pairs = {key: rows for key, rows in preference_pairs(cp).items() if key in current and len(rows) >= MIN_PAIRS}
    report = {"status": "no_pairs" if not pairs else "kept", "steps": {}}
    fitted = 0
    for step_id, rows in pairs.items():
        entry = report["steps"][step_id] = {"pairs": len(rows)}
        try:
            known = rewards.get(step_id)
            if known is not None and await agreement(known["source"], rows) == 1:
                rewards[step_id] = {**known, "pairs": len(rows)}
                entry["outcome"] = "kept"
                continue
            remaining = getattr(call, "remaining", None)
            if fitted >= config["max_steps"] or (isinstance(remaining, int) and remaining < 12):
                entry["outcome"] = "deferred"
                continue
            holdout = rows[-max(1, len(rows) // 3):]
            fit = rows[:len(rows) - len(holdout)]
            fitted += 1
            step = current[step_id]
            reply = await call("STEP_REWARD", {
                "guide": cp["spec"]["guide"], "step": {"id": step_id, "op": step["op"], "arg": step["arg"]},
                "pairs": [{k: pair[k] for k in ("sources", "better", "worse")} for pair in fit]})
            source = reply.get("reward") if isinstance(reply, dict) else None
            if source is None:
                entry.update(outcome="declined", reason=str((reply or {}).get("reason", ""))[:300])
                rewards.pop(step_id, None)
                continue
            check_source(source, 2)
            fit_score, held_score = await agreement(source, fit), await agreement(source, holdout)
            entry.update(fit_agreement=fit_score, holdout_agreement=held_score)
            if fit_score == 1 and held_score == 1:
                rewards[step_id] = {"source": source, "property": str(reply.get("property", ""))[:300],
                                    "pairs": len(rows), "holdout_pairs": len(holdout)}
                entry["outcome"] = "accepted"
                report["status"] = "fitted"
            else:
                rewards.pop(step_id, None)
                entry["outcome"] = "rejected_misaligned"
        except Exception as error:  # noqa: BLE001 - an optional hint must never stop the round.
            rewards.pop(step_id, None)
            entry.update(outcome="error", reason=f"{type(error).__name__}: {error}"[:300])
    return rewards, report


async def score_traces(rewards, runs):
    """{case id: {step id: {score, pairs, property}}} for the rewarded steps that ran. One process per reward."""
    scores = {case_id: {} for case_id in runs}
    for step_id, reward in rewards.items():
        rows = [(case_id, row) for case_id, run in runs.items() for row in run.get("trace", [])
                if row["id"] == step_id and "output" in row and not row.get("skipped")]
        if not rows:
            continue
        try:
            values = await _values(reward["source"], [(row["inputs"], row["output"]) for _, row in rows])
        except CodeStepError:
            continue
        for (case_id, _), value in zip(rows, values):
            if value is not None:
                scores[case_id][step_id] = {"score": round(value, 4), "pairs": reward["pairs"],
                                            "property": reward["property"]}
    return scores
