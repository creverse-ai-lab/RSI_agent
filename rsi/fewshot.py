"""Attach worked examples to model steps and measure the result as one more candidate.

Demonstrations come only from the design split, never from development or final cases. A design case the
current pipeline already solves contributes each model step's actual input and output (bootstrapped).
For a single model step that reads the project input and produces the pipeline output, an unsolved
design case contributes its reference output directly (labeled).
"""
import json

from .joint_search import llm_steps
from .pipeline import MAX_EXAMPLES, validate_pipeline
from .reliability import readiness

MAX_EXAMPLE_CHARS = 4000


def few_shot_config(manifest):
    """By default examples are tried only when a round has nothing selectable.

    `few_shot: false` disables the stage, `always: true` tries it whenever a development case is unsolved,
    and `max_examples` bounds the demonstrations per step.
    """
    raw = manifest.get("few_shot", True)
    if raw is False:
        return None
    if raw is True:
        raw = {}
    limit = raw.get("max_examples", 3) if isinstance(raw, dict) else None
    if (not isinstance(raw, dict) or set(raw) - {"max_examples", "always"} or type(raw.get("always", False)) is not bool
            or type(limit) is not int or not 1 <= limit <= MAX_EXAMPLES):
        raise ValueError(f"few_shot must be a boolean or {{\"max_examples\": 1..{MAX_EXAMPLES}, \"always\": boolean}}")
    return {"max_examples": limit, "always": raw.get("always", False)}


def _solved(run):
    grade = run.get("grade", {})
    return not run.get("execution_error") and "error" not in run and grade.get("score") is not None \
        and readiness(grade) == "ready"


def _improvable(run):
    return bool(run.get("execution_error")) or (run.get("grade", {}).get("score") is not None and not _solved(run))


def _open(step):
    return step["op"] == "llm" and not {"each", "samples", "examples"} & step.keys()


def target_steps(pipeline, cases):
    """Model steps without examples; those named by a confirmed finding when any is."""
    available = [step["id"] for step in pipeline["steps"] if _open(step)]
    blamed = {item.get("step") for row in cases for item in row.get("items", [])
              if item.get("validity", {}).get("status") == "confirmed"}
    return [key for key in available if key in blamed] or available


def demonstrations(pipeline, design, runs, targets, limit):
    """Return ({step id: examples}, counts by origin)."""
    found = {key: [] for key in targets}
    counts = {"bootstrapped": 0, "labeled": 0}

    def add(key, sources, output, origin):
        row = {"sources": sources, "output": output}
        size = len(json.dumps(row, ensure_ascii=False))
        if size <= MAX_EXAMPLE_CHARS and row not in found[key] and len(found[key]) < limit:
            found[key].append(row)
            counts[origin] += 1

    last = pipeline["steps"][-1]
    for case in design:
        run = runs.get(case["id"], {})
        if _solved(run):
            for row in run.get("trace", []):
                if row["id"] in found and "output" in row and not row.get("skipped"):
                    add(row["id"], row["inputs"], row["output"], "bootstrapped")
        elif last["id"] in found and last["sources"] == ["input"] and "expected" in case:
            add(last["id"], {"input": case["input"]}, case["expected"], "labeled")
    return {key: rows for key, rows in found.items() if rows}, counts


async def few_shot_candidate(call, cp, manifest, active, evaluate, digest, comparison):
    """Return (report, new arms, design runs to cache)."""
    config = few_shot_config(manifest)
    spec, pipeline, design = cp["spec"], cp["pipeline"], manifest.get("design", [])
    cache = cp.get("design_runs")
    if config is None:
        return {"status": "disabled"}, {}, cache
    if cp.get("held_scopes") or spec.get("frozen_diagnostic"):
        return {"status": "skipped", "reason": "A held rubric or frozen diagnostic fixes the pipeline under study."}, {}, cache
    targets = target_steps(pipeline, cp["cases"])
    if not design or not targets:
        return {"status": "skipped", "reason": "No design example or no model step that can take examples."}, {}, cache
    # An output the rubric cannot score is a question for the rubric, not something examples can improve.
    if not any(_improvable(cp["runs"][case["id"]]) for case in active):
        return {"status": "skipped", "reason": "No scored development case is short of ready."}, {}, cache
    if not config["always"] and any(arm["comparison"]["eligible"] for arm in cp["candidates"].values()):
        return {"status": "skipped", "reason": "A selectable candidate already exists this round."}, {}, cache
    grading = int(spec.get("metric") == "semantic")
    width = llm_steps(pipeline) + grading
    reserve = len(manifest["final"]) * 2 * width
    key = digest(pipeline)
    known = cache is not None and cache["pipeline_id"] == key
    needed = len(active) * width + (0 if known else len(design) * width)
    remaining = getattr(call, "remaining", None)
    if isinstance(remaining, int) and remaining < needed + reserve:
        return {"status": "skipped", "reason": "Insufficient remaining requests for an example trial and final verification."}, {}, cache
    report = {"status": "withheld"}
    try:
        if not known:
            cache = {"pipeline_id": key, "runs": await evaluate(call, spec, pipeline, design)}
        examples, counts = demonstrations(pipeline, design, cache["runs"], targets, config["max_examples"])
        if not examples:
            return {"status": "skipped", "reason": "No design example produced a usable demonstration."}, {}, cache
        plan = {"steps": [{**step, "examples": examples[step["id"]]} if step["id"] in examples else step
                          for step in pipeline["steps"]]}
        validate_pipeline(plan)
        plan_id = digest(plan)
        report.update(pipeline_id=plan_id, steps={step: len(rows) for step, rows in examples.items()}, origins=counts)
        tried = {plan_id for rd in cp["rounds"] if (rd.get("few_shot") or {}).get("pipeline_id") == plan_id}
        if plan_id in cp["candidates"] or tried:
            return {**report, "status": "already_compared"}, {}, cache
        base = {case["id"]: cp["runs"][case["id"]] for case in active}
        runs = await evaluate(call, spec, plan, active)
        arm = {"pipeline": plan, "runs": runs, "comparison": comparison(base, runs)}
        outcome = "eligible" if arm["comparison"]["eligible"] else "not_eligible"
        return {**report, "status": "compared", "outcome": outcome}, {plan_id: arm}, cache
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        return {**report, "reason": str(error)}, {}, cache
