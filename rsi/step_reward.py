"""Local rewards for pipeline steps, fitted to the final grade.

Earlier trials in a run sometimes differ at exactly one step: the same case reaches that step with the
same inputs, the step returns a different output, every later step is unchanged, and the final grade
moves. Each such pair says which of two outputs of that step the whole task preferred. A reviewer role
writes a small pure function `run(sources, output)` scoring one output from 0 to 1. It is kept only if it
ranks every fitted pair and every held-out pair the same way the final grade did. The router then sees
each step's score on a failing case as a hint about where the output first departs.

An accepted reward also screens instruction variants for its step. Each variant runs that step alone on
the inputs the step already received, the reward scores the outputs, and only the best variant is run
through the whole pipeline and graded. If that full run contradicts the reward, the reward is dropped.
"""
import asyncio
import json

from .joint_search import llm_steps
from .pipeline import PipelineExecutionError, execute, validate_pipeline
from .reliability import readiness
from .sandbox import CodeStepError, check_source, run_calls

MIN_PAIRS = 2
MAX_PAIRS = 8
MAX_PAIR_CHARS = 6000


def step_reward_config(manifest):
    """`step_rewards: false` disables fitting and search.

    `max_steps` bounds new rewards per round. `search: false` keeps rewards as router hints only,
    `variants` is how many instructions one search screens, and `always: true` searches even when the
    round already has a selectable candidate.
    """
    raw = manifest.get("step_rewards", True)
    if raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - {"max_steps", "search", "variants", "always"}:
        raise ValueError("step_rewards must be a boolean or an object of max_steps, search, variants and always")
    config = {"max_steps": raw.get("max_steps", 2), "search": raw.get("search", True),
              "variants": raw.get("variants", 3), "always": raw.get("always", False)}
    if (type(config["max_steps"]) is not int or not 1 <= config["max_steps"] <= 6
            or type(config["variants"]) is not int or not 2 <= config["variants"] <= 4
            or type(config["search"]) is not bool or type(config["always"]) is not bool):
        raise ValueError("step_rewards needs max_steps 1..6, variants 2..4 and boolean search and always")
    return config


def _same(a, b):
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)


def _arms(cp):
    arms = [(cp["initial"], cp["initial_dev"]), (cp["pipeline"], cp["runs"])]
    for rd in cp["rounds"]:
        arms.extend((arm["pipeline"], arm["runs"]) for arm in rd["candidates"].values())
    return arms


def _score(run):
    if run.get("execution_error") or "error" in run:
        return None
    return run.get("grade", {}).get("score")


def preference_pairs(cp):
    """{step id: [{case_id, sources, better, worse}]} from trials that differ at that step alone."""
    seen = {}
    for pipeline, runs in _arms(cp):
        ids = [step["id"] for step in pipeline["steps"]]
        for case_id, run in runs.items():
            score = _score(run)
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
                if (score == other_score or suffix != other_suffix or not _same(inputs, other_inputs)
                        or _same(output, other_output)):
                    continue
                better, worse = (output, other_output) if score > other_score else (other_output, output)
                pair = {"case_id": case_id, "sources": inputs, "better": better, "worse": worse}
                found = pairs.setdefault(step_id, [])
                if (len(json.dumps(pair, ensure_ascii=False)) <= MAX_PAIR_CHARS and len(found) < MAX_PAIRS
                        and not any(_same(pair, old) for old in found)):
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


async def score_trace(rewards, run):
    """{step id: {score, pairs, property}} for the rewarded steps that ran in this trace."""
    scores = {}
    for row in run.get("trace", []):
        reward = rewards.get(row["id"])
        if reward is None or "output" not in row or row.get("skipped"):
            continue
        try:
            value, = await _values(reward["source"], [(row["inputs"], row["output"])])
        except CodeStepError:
            continue
        if value is not None:
            scores[row["id"]] = {"score": round(value, 4), "pairs": reward["pairs"], "property": reward["property"]}
    return scores


def _improvable(run):
    grade = run.get("grade", {})
    return bool(run.get("execution_error")) or (grade.get("score") is not None and readiness(grade) != "ready")


def _step_rows(pipeline, runs, index):
    """{case id: the trace up to and including this step} for cases where the step really ran."""
    rows = {}
    for case_id, run in runs.items():
        trace = run.get("trace", [])
        if (len(trace) > index and trace[index]["id"] == pipeline["steps"][index]["id"] and "output" in trace[index]
                and not trace[index].get("skipped") and all("output" in row and "error" not in row for row in trace[:index])):
            rows[case_id] = trace[:index + 1]
    return rows


async def step_search_candidate(call, cp, manifest, active, evaluate, digest, comparison):
    """Return (report, new arms, rewards). The rewards lose a step whose reward the full run contradicted."""
    config = step_reward_config(manifest)
    rewards = dict(cp.get("step_rewards") or {})
    spec, pipeline = cp["spec"], cp["pipeline"]
    if config is None or not config["search"]:
        return {"status": "disabled"}, {}, rewards
    if cp.get("held_scopes") or spec.get("frozen_diagnostic"):
        return {"status": "skipped", "reason": "A held rubric or frozen diagnostic fixes the pipeline under study."}, {}, rewards
    targets = [index for index, step in enumerate(pipeline["steps"])
               if step["op"] == "llm" and step["id"] in rewards and not {"each", "samples"} & step.keys()]
    if not targets:
        return {"status": "skipped", "reason": "No model step has an accepted local reward yet."}, {}, rewards
    runs = {case["id"]: cp["runs"][case["id"]] for case in active}
    unsolved = [key for key, run in runs.items() if _improvable(run)]
    if not unsolved:
        return {"status": "skipped", "reason": "No scored development case is short of ready."}, {}, rewards
    if not config["always"] and any(arm["comparison"]["eligible"] for arm in cp["candidates"].values()):
        return {"status": "skipped", "reason": "A selectable candidate already exists this round."}, {}, rewards
    report = {"status": "withheld"}
    try:
        # Search the rewarded step whose current outputs score lowest on the unsolved cases.
        standing = {}
        for index in targets:
            step_id = pipeline["steps"][index]["id"]
            rows = _step_rows(pipeline, runs, index)
            keys = [key for key in unsolved if key in rows]
            if not keys:
                continue
            values = await _values(rewards[step_id]["source"], [(rows[k][-1]["inputs"], rows[k][-1]["output"]) for k in rows])
            scores = {key: value or 0.0 for key, value in zip(rows, values)}
            standing[index] = (sum(scores[k] for k in keys) / len(keys), rows, scores)
        if not standing:
            return {"status": "skipped", "reason": "The rewarded steps did not run on the unsolved cases."}, {}, rewards
        index = min(standing, key=lambda i: (standing[i][0], i))
        shortfall, rows, current = standing[index]
        step = pipeline["steps"][index]
        report.update(step=step["id"], current_local_mean=round(sum(current.values()) / len(current), 4))
        if shortfall >= 1:
            return {**report, "status": "skipped", "reason": "The local rewards see no shortfall on the unsolved cases."}, {}, rewards
        grading = int(spec.get("metric") == "semantic")
        width = llm_steps(pipeline) + grading
        needed = 1 + config["variants"] * len(rows) + len(active) * width + len(manifest["final"]) * 2 * width
        remaining = getattr(call, "remaining", None)
        if isinstance(remaining, int) and remaining < needed:
            return {**report, "status": "skipped", "reason": "Insufficient remaining requests for a step search."}, {}, rewards
        findings = [{"claim": item.get("claim"), "need": item.get("need")} for row in cp["cases"]
                    for item in row.get("items", [])
                    if item.get("step") == step["id"] and item.get("validity", {}).get("status") == "confirmed"][:6]
        reply = await call("R7", {"mode": "step_variants", "spec": spec, "pipeline": pipeline, "step": step,
                                  "findings": findings, "reward_property": rewards[step["id"]]["property"],
                                  "max_variants": config["variants"]})
        proposed = reply.get("variants") if isinstance(reply, dict) else None
        if not isinstance(proposed, list):
            raise ValueError("step_variants must return a variants list")
        texts = []
        for row in proposed[:config["variants"]]:
            text = row.get("arg") if isinstance(row, dict) else None
            if isinstance(text, str) and text.strip() and text != step["arg"] and text not in texts:
                texts.append(text)
        if not texts:
            return {**report, "status": "declined", "reason": str((reply or {}).get("reason", ""))[:300]}, {}, rewards
        inputs = {case["id"]: case["input"] for case in active}

        async def local(text):
            plan = {"steps": [*pipeline["steps"][:index], {**step, "arg": text}]}
            validate_pipeline(plan)

            async def one(key):
                try:
                    return (await execute(call, plan, inputs[key], reuse_prefix=rows[key][:index]))["output"]
                except PipelineExecutionError:
                    return None
            outputs = await asyncio.gather(*(one(key) for key in rows))
            values = await _values(rewards[step["id"]]["source"],
                                   [(rows[key][-1]["inputs"], output) for key, output in zip(rows, outputs)])
            return {key: value or 0.0 for key, value in zip(rows, values)}

        scored = await asyncio.gather(*(local(text) for text in texts))
        base_mean = sum(current.values()) / len(current)
        trials = []
        for text, scores in zip(texts, scored):
            mean = sum(scores.values()) / len(scores)
            harmed = sorted(key for key in scores if scores[key] < current[key])
            trials.append({"arg": text, "local_mean": round(mean, 4), "harmed_cases": harmed,
                           "outcome": "screened_out" if mean <= base_mean or harmed else "pending"})
        report["variants"] = trials
        report["local_runs"] = len(texts) * len(rows)
        best = max((t for t in trials if t["outcome"] == "pending"), key=lambda t: t["local_mean"], default=None)
        if best is None:
            return {**report, "status": "screened_out",
                    "reason": "No variant scored above the current step on its local reward."}, {}, rewards
        for trial in trials:
            if trial["outcome"] == "pending" and trial is not best:
                trial["outcome"] = "not_the_best_locally"
        plan = {"steps": [{**step, "arg": best["arg"]} if i == index else other
                          for i, other in enumerate(pipeline["steps"])]}
        key = digest(plan)
        report.update(pipeline_id=key)
        if key in cp["candidates"]:
            best["outcome"] = "already_compared"
            return {**report, "status": "already_compared"}, {}, rewards
        full = await evaluate(call, spec, plan, active)
        arm = {"pipeline": plan, "runs": full, "comparison": comparison(runs, full)}
        gain = arm["comparison"]["mean_gain"]
        best["outcome"] = "eligible" if arm["comparison"]["eligible"] else "not_eligible"
        report.update(outcome=best["outcome"], mean_gain=gain)
        if gain is not None and gain < 0:
            # The reward preferred an output the final grade liked less: it no longer tracks the task.
            rewards.pop(step["id"], None)
            report["reward_dropped"] = True
        return {**report, "status": "compared"}, {key: arm}, rewards
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        return {**report, "reason": str(error)}, {}, rewards
