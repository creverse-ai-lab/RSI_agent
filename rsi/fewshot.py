"""Attach worked examples to model steps and measure the result as one more candidate.

Demonstrations come only from the design split, never from development or final cases. A design case the
current pipeline already solves contributes each model step's actual input and output (bootstrapped).
For a single model step that reads the project input and produces the pipeline output, an unsolved
design case contributes its reference output directly (labeled).
"""
import json
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType

from .pipeline import MAX_EXAMPLES, validate_pipeline
from .reliability import falls_short, is_ready
from .trial import LOCKED, case_cost, final_reserve, has_selectable, left, locked, measure

MAX_EXAMPLE_CHARS = 4000
# Cases a run keeps away from everything it optimizes or calibrates on.
HELD_OUT = ("final", "design_validation", "frozen_controls")
# The held-out inputs of the other projects of the run in progress (held_inputs), which its R7 replies must not show.
# A context variable, so concurrent runs and a run that failed do not see each other's.
HELD_ELSEWHERE = ContextVar("held_elsewhere", default=MappingProxyType({}))


def canonical(value):
    """Exact JSON identity: 1, 1.0 and true are different inputs."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def held_out(manifest):
    """(split, case) for every held-out case of a manifest."""
    for split in HELD_OUT:
        for case in manifest.get(split) or []:
            if isinstance(case, dict) and "input" in case:
                yield split, case


def check_held_out_examples(pipeline, *projects):
    """Refuse a starting pipeline whose worked examples show a held-out case's input with its answer.

    Examples are part of every TASK request of their step and of the pipeline that diagnosis and repair roles read,
    whether or not this run tries few-shot itself. Only the project input a step reads directly is compared, with the
    held-out cases of its own project or of the other projects one run optimizes, benchmarks or chooses roles on.
    """
    if pipeline is not None and (found := _repeated(validate_pipeline(pipeline)["steps"], held_inputs(*projects))):
        step, (project, split, case) = found
        raise ValueError(f"step {step}: a worked example repeats the input of {split} case {case!r} of project {project!r}")


@contextmanager
def held_elsewhere(*projects):
    """Within this block, every graph built also refuses R7 examples of these projects' held-out inputs."""
    token = HELD_ELSEWHERE.set({**held_inputs(*projects), **HELD_ELSEWHERE.get()})
    try:
        yield
    finally:
        HELD_ELSEWHERE.reset(token)


def held_inputs(*projects):
    """{canonical input: (project, split, case id)} of the held-out cases of these projects."""
    held = {}
    for project in projects:
        for split, case in held_out(project):
            held.setdefault(canonical(case["input"]), (project.get("project"), split, case.get("id")))
    return held


class HeldOutExample(RuntimeError, ValueError):
    """An R7 reply that cannot be used because it shows a held-out input. Like a request that never completed, it says
    nothing about the repair or the code being compared: a RuntimeError there, and still a ValueError to a run's start."""


def check_generated_examples(proposal, held):
    """Refuse an R7 reply whose new or edited steps show a held-out input as a worked example.

    Checked as the reply arrives, before it is executed, recorded or quoted back in a retry. Steps come from
    `pipeline` (initial design, single redesign), `candidates[].pipeline` (redesign) and `edits[].after` (patch).
    A malformed reply is left to the validation that already reports it. The error names no case: it may be recorded
    where later roles read it.
    """
    if not isinstance(proposal, dict):
        return
    steps = []
    for row in [proposal, *_list(proposal.get("candidates"))]:
        plan = row.get("pipeline") if isinstance(row, dict) else None
        steps += _list(plan.get("steps")) if isinstance(plan, dict) else []
    steps += [edit.get("after") for edit in _list(proposal.get("edits")) if isinstance(edit, dict)]
    if found := _repeated(steps, held):
        raise HeldOutExample(f"R7 step {found[0]}: a worked example repeats a held-out input")


def _list(value):
    return value if isinstance(value, list) else []


def _repeated(steps, held):
    """(step id, what `held` says of the input) of the first worked example that shows a held input, or None."""
    for step in steps:
        rows = step.get("examples") if isinstance(step, dict) else None
        for row in _list(rows):
            sources = row.get("sources") if isinstance(row, dict) else None
            if not isinstance(sources, dict) or "input" not in sources:
                continue
            try:
                found = held.get(canonical(sources["input"]))
            except (TypeError, ValueError):
                continue
            if found:
                return step.get("id"), found
    return None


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


def _open(step):
    return step["op"] == "llm" and not {"each", "samples", "examples"} & step.keys()


def target_steps(pipeline, cases):
    """Model steps without examples; those named by a confirmed finding when any is."""
    available = [step["id"] for step in pipeline["steps"] if _open(step)]
    blamed = {item.get("step") for row in cases for item in row.get("items", [])
              if item.get("validity", {}).get("status") == "confirmed" and isinstance(item.get("step"), str)}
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
        if is_ready(run):
            for row in run.get("trace", []):
                if row["id"] in found and "output" in row and not row.get("skipped"):
                    add(row["id"], row["inputs"], row["output"], "bootstrapped")
        elif last["id"] in found and last["sources"] == ["input"] and "expected" in case:
            add(last["id"], {"input": case["input"]}, case["expected"], "labeled")
    return {key: rows for key, rows in found.items() if rows}, counts


def lost_runs(runs):
    """Whether a design run's request or grade never completed. A wrong or failed output is graded and is no loss."""
    return any("error" in run for run in runs.values())


async def few_shot_candidate(call, cp, manifest, active, evaluate, digest, comparison):
    """Return (report, new arms, design runs to cache)."""
    config = few_shot_config(manifest)
    spec, pipeline, design = cp["spec"], cp["pipeline"], manifest.get("design", [])
    cache = cp.get("design_runs")
    if config is None:
        return {"status": "disabled"}, {}, cache
    if locked(cp):
        return LOCKED, {}, cache
    targets = target_steps(pipeline, cp["cases"])
    if not design or not targets:
        return {"status": "skipped", "reason": "No design example or no model step that can take examples."}, {}, cache
    # An output the rubric cannot score is a question for the rubric, not something examples can improve.
    if not any(falls_short(cp["runs"][case["id"]]) for case in active):
        return {"status": "skipped", "reason": "No scored development case is short of ready."}, {}, cache
    if not config["always"] and has_selectable(cp):
        return {"status": "skipped", "reason": "A selectable candidate already exists this round."}, {}, cache
    width = case_cost(spec, pipeline)
    key = digest(pipeline)
    known = cache is not None and cache["pipeline_id"] == key
    needed = (len(active) + (0 if known else len(design))) * width
    if left(call, needed, reserve=final_reserve(manifest, width)) < needed:
        return {"status": "skipped", "reason": "Insufficient remaining requests for an example trial and final verification."}, {}, cache
    report = {"status": "withheld"}
    try:
        if not known:
            cache = {"pipeline_id": key, "runs": await evaluate(call, spec, pipeline, design)}
        if lost_runs(cache["runs"]):
            # Read from the cache too, so a later round reports the same loss without asking again. Whatever the other
            # design cases or a labeled example still offer, this trial is not the one asked for.
            report["incomplete"] = True
        examples, counts = demonstrations(pipeline, design, cache["runs"], targets, config["max_examples"])
        if not examples:
            return {**report, "status": "skipped", "reason": "No design example produced a usable demonstration."}, {}, cache
        plan = {"steps": [{**step, "examples": examples[step["id"]]} if step["id"] in examples else step
                          for step in pipeline["steps"]]}
        validate_pipeline(plan)
        plan_id = digest(plan)
        report.update(pipeline_id=plan_id, steps={step: len(rows) for step, rows in examples.items()}, origins=counts)
        tried = {plan_id for rd in cp["rounds"] if (rd.get("few_shot") or {}).get("pipeline_id") == plan_id}
        if plan_id in cp["candidates"] or tried:
            return {**report, "status": "already_compared"}, {}, cache
        base = {case["id"]: cp["runs"][case["id"]] for case in active}
        arm, outcome = await measure(call, spec, plan, active, base, evaluate, comparison)
        return {**report, "status": "compared", "outcome": outcome}, {plan_id: arm}, cache
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        return {**report, "reason": str(error)}, {}, cache
