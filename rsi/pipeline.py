"""Validate and run a versioned, declarative project pipeline.

A step applies one op to its sources. Three optional fields change how the op is scheduled:
`when` runs it only if a condition holds (otherwise an earlier value passes through),
`each` applies it to every element of one list source, and `samples` repeats an llm step.
An llm step may also carry `examples`: worked inputs and outputs of that same step.
A scalar llm step may declare `revise_on_rejection` for one retry after a code check rejects its output.
"""
import asyncio
import json
import time
from functools import lru_cache

import jmespath
from jmespath.exceptions import JMESPathError

from .model import BudgetExceeded, step_parameters
from .sandbox import check_source, check_tests, run_calls, run_calls_now


OPS = {"llm", "select", "strip", "join", "replace", "expr", "code"}
STEP_OPTIONS = {"parameters", "when", "each", "samples", "tests", "examples", "revise_on_rejection"}
MAX_FANOUT = 24
MAX_SAMPLES = 5
MAX_EXAMPLES = 5


class PipelineExecutionError(ValueError):
    """A pipeline step failed on this input; completed and failing steps are retained."""

    def __init__(self, step_id, reason, trace, usage, elapsed_seconds):
        super().__init__(f"{step_id}: {reason}")
        self.step_id = step_id
        self.trace = trace
        self.usage = usage
        self.elapsed_seconds = elapsed_seconds


@lru_cache(maxsize=512)
def _expression(arg):
    if not arg.strip() or len(arg) > 4096:
        raise ValueError("expr.arg must be a nonempty JMESPath expression of at most 4096 characters")
    try:
        return jmespath.compile(arg)
    except (JMESPathError, RecursionError) as err:
        raise ValueError(f"invalid JMESPath expression: {err}") from None


def _replacement(arg):
    try:
        pair = json.loads(arg)
    except ValueError:
        raise ValueError("replace.arg must encode a JSON pair of strings") from None
    if (not isinstance(pair, list) or len(pair) != 2
            or not all(isinstance(v, str) for v in pair) or not pair[0]):
        raise ValueError("replace.arg must encode [nonempty old string, new string]")
    return pair


def validate_pipeline(pipeline):
    if not isinstance(pipeline, dict) or set(pipeline) != {"steps"}:
        raise ValueError("pipeline must contain exactly the steps field")
    steps = pipeline["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
        raise ValueError("pipeline must have 1 to 12 steps")
    available = {"input"}
    writer = None
    writer_descendants = set()
    steps_by_id = {}
    for step in steps:
        if not isinstance(step, dict) or set(step) - STEP_OPTIONS != {"id", "op", "arg", "sources"}:
            raise ValueError("each step must have id, op, arg and sources")
        step_id, op, arg, sources = (step[k] for k in ("id", "op", "arg", "sources"))
        if "parameters" in step:
            if op != "llm":
                raise ValueError("Only an llm step accepts model parameters")
            step_parameters(step["parameters"])
        if not isinstance(step_id, str) or not step_id.strip() or step_id in available:
            raise ValueError("step ids must be nonempty, unique and distinct from input")
        if not isinstance(op, str) or op not in OPS or not isinstance(arg, str):
            raise ValueError(f"invalid op or arg in step {step_id}")
        if (not isinstance(sources, list) or not sources
                or any(not isinstance(s, str) or s not in available for s in sources)
                or len(set(sources)) != len(sources)):
            raise ValueError(f"step {step_id} needs distinct sources from input or earlier steps")
        if op in {"select", "strip", "replace", "expr"} and len(sources) != 1:
            raise ValueError(f"{op} needs exactly one source")
        if op in {"llm", "select"} and not arg.strip():
            raise ValueError(f"{op} needs a nonempty arg")
        if op == "replace":
            _replacement(arg)
        if op == "expr":
            _expression(arg)
        if op == "strip" and arg != "":
            raise ValueError("strip takes an empty arg")
        if op == "code":
            check_source(arg, len(sources))
        if "tests" in step:
            if op != "code":
                raise ValueError("Only a code step accepts tests")
            check_tests(step["tests"], len(sources))
        if "when" in step:
            when = step["when"]
            if (not isinstance(when, dict) or set(when) != {"on", "test", "else"}
                    or any(not isinstance(when[key], str) for key in when)
                    or when["on"] not in available or when["else"] not in available):
                raise ValueError(f"step {step_id}: when needs on and else naming input or earlier steps, and a test")
            _expression(when["test"])
        if "each" in step and step["each"] not in sources:
            raise ValueError(f"step {step_id}: each must name one of the step's sources")
        if "samples" in step:
            if op != "llm" or "each" in step:
                raise ValueError("samples applies to an llm step without each")
            if type(step["samples"]) is not int or not 2 <= step["samples"] <= MAX_SAMPLES:
                raise ValueError(f"samples must be an integer from 2 to {MAX_SAMPLES}")
        if "examples" in step:
            examples = step["examples"]
            if op != "llm" or "each" in step or "samples" in step:
                raise ValueError("examples apply to an llm step without each or samples")
            if (not isinstance(examples, list) or not 1 <= len(examples) <= MAX_EXAMPLES
                    or any(not isinstance(row, dict) or set(row) != {"sources", "output"}
                           or not isinstance(row["sources"], dict) or set(row["sources"]) != set(sources)
                           for row in examples)):
                raise ValueError(f"step {step_id}: examples need 1 to {MAX_EXAMPLES} rows of this step's sources and an output")
            try:
                json.dumps(examples, allow_nan=False)
            except (TypeError, ValueError):
                raise ValueError(f"step {step_id}: examples must be JSON values") from None
        if "revise_on_rejection" in step:
            checks = step["revise_on_rejection"]
            if writer is not None or op != "llm" or "each" in step or "samples" in step:
                raise ValueError("revise_on_rejection applies to one scalar llm step")
            if (not isinstance(checks, list) or not checks
                    or any(not isinstance(check, str) for check in checks)
                    or len(set(checks)) != len(checks)):
                raise ValueError("revise_on_rejection needs a nonempty list of distinct check ids")
            writer = step
        elif writer is not None and (writer["id"] in sources or writer_descendants.intersection(sources)):
            writer_descendants.add(step_id)
        available.add(step_id)
        steps_by_id[step_id] = step
    if writer is not None:
        for check in writer["revise_on_rejection"]:
            if (check not in writer_descendants or steps_by_id[check]["op"] != "code"
                    or "each" in steps_by_id[check]):
                raise ValueError(f"revise_on_rejection check {check!r} must be a downstream scalar code step "
                                 "that depends on the writer through sources")
    return pipeline


def dependencies(step):
    """Every earlier value a step can read, including its condition and pass-through value."""
    when = step.get("when")
    return [*step["sources"], *([when["on"], when["else"]] if when else [])]


def step_shape(step):
    """A step as its op and scheduling fields, with none of the project's text: "code + when, tests"."""
    extras = [key for key in (*STRUCTURE_FIELDS, "examples", "tests") if key in step]
    return step["op"] + (" + " + ", ".join(extras) if extras else "")


STRUCTURE_FIELDS = ("when", "each", "samples", "revise_on_rejection")


def pipeline_structure(pipeline):
    """What a structure lock keeps fixed: the steps in order, each with its id, op, sources and scheduling.

    A step's arg (prompt text, code body, expression), its examples, its tests and its model parameters are
    content, not structure, and stay editable.
    """
    return [{"id": step["id"], "op": step["op"], "sources": list(step["sources"]),
             **{key: step[key] for key in STRUCTURE_FIELDS if key in step}} for step in pipeline["steps"]]


def structure_locked(spec):
    return spec.get("pipeline_form") == "preserve"


def llm_calls(step, fanout=1):
    """TASK requests one execution of this step makes when its `each` list has `fanout` elements."""
    if step["op"] != "llm":
        return 0
    return step.get("samples", fanout if "each" in step else 1)


def seen_fanout(runs):
    """The largest fan-out of an `each` llm step in these runs' traces, at least 1."""
    return max([1, *(step.get("calls", 1) for run in runs for step in run.get("trace", [])
                     if step.get("op") == "llm" and "each" in step)])


def _offline(step, values):
    sources = {name: values[name] for name in step["sources"]}
    when = step.get("when")
    if when is not None:
        held = _expression(when["test"]).search(values[when["on"]])
        if held is None or held is False or held in ("", [], {}):
            return values[when["else"]]
    batches = [sources]
    if "each" in step:
        elements = sources[step["each"]]
        if not isinstance(elements, list) or len(elements) > MAX_FANOUT:
            raise ValueError("each needs a short list")
        batches = [{**sources, step["each"]: element} for element in elements]
    if step["op"] == "code":
        rows = run_calls_now(step["arg"], [list(inputs.values()) for inputs in batches])
        if any("error" in row for row in rows):
            raise ValueError("code failed")
        outputs = [row["ok"] for row in rows]
    else:
        outputs = [_tool(step["op"], step["arg"], list(inputs.values())) for inputs in batches]
    return outputs if "each" in step else outputs[0]


def fanouts(pipeline, case_input, seen=1):
    """TASK requests of every `each` llm step on this input, by step id. Steps no model output feeds are run here
    without a request, so a list they produce is counted exactly; any other list counts as `seen`. Only the counts
    leave this function: held-out inputs pass through it for the final-evaluation reserve."""
    values, counts = {"input": case_input}, {}
    for step in pipeline["steps"]:
        if step["op"] == "llm":
            if "each" in step:
                elements = values.get(step["each"])
                counts[step["id"]] = (min(len(elements), MAX_FANOUT) if step["each"] in values and isinstance(elements, list)
                                      else seen)
            continue
        if all(name in values for name in dependencies(step)):
            try:
                values[step["id"]] = _offline(step, values)
            except (ValueError, TypeError, ArithmeticError, JMESPathError, RecursionError):
                pass
    return counts


def trace_task_calls(trace):
    calls = 0
    for step in trace:
        if step.get("reused"):
            continue
        if step.get("op") == "llm":
            calls += step.get("calls", 1)
        if "revision" in step:
            calls += trace_task_calls(step["revision"]["previous_trace"])
    return calls


def _tool(op, arg, values):
    value = values[0]
    if op == "expr":
        try:
            result = _expression(arg).search(value)
            # An isolated expression reference such as &name is not a JSON value.
            json.dumps(result, allow_nan=False)
        except (JMESPathError, ValueError, TypeError, RecursionError) as err:
            raise ValueError(f"expr could not produce JSON: {err}") from None
        return result
    if op == "select":
        if not isinstance(value, dict) or arg not in value:
            raise ValueError("select needs an object containing the specified key")
        return value[arg]
    if not all(isinstance(v, str) for v in values):
        raise ValueError(f"{op} needs string inputs")
    if op == "join":
        return arg.join(values)
    if op == "strip":
        return value.strip()
    old, new = _replacement(arg)
    return value.replace(old, new)


async def execute(call, pipeline, case_input, *, reuse_prefix=()):
    """Return the last step's JSON value, actual per-step I/O, usage and elapsed time."""
    validate_pipeline(pipeline)
    values = {"input": case_input}
    trace = []
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0,
             "estimated_cost_range_usd": {"min": 0.0, "max": 0.0}}
    started = time.monotonic()
    steps = pipeline["steps"]
    if len(reuse_prefix) > len(steps):
        raise ValueError("A frozen prefix cannot exceed the candidate pipeline")
    writer_index = next((i for i, step in enumerate(steps) if "revise_on_rejection" in step), None)
    revision = None
    previous_trace = None
    index = 0
    while index < len(steps):
        step = steps[index]
        op, arg = step["op"], step["arg"]
        sources = {name: values[name] for name in step["sources"]}
        step_start = time.monotonic()
        entry = {"id": step["id"], "op": op, "arg": arg, "inputs": sources, "source_order": list(sources)}
        if "parameters" in step:
            entry["parameters"] = step["parameters"]
        elif op == "llm" and isinstance(getattr(call, "default_parameters", None), dict):
            entry["effective_parameters"] = getattr(call, "role_parameters", {}).get("TASK", call.default_parameters)
        for key in STRUCTURE_FIELDS:
            if key in step:
                entry[key] = step[key]
        if "examples" in step:
            entry["example_count"] = len(step["examples"])
        if index < len(reuse_prefix):
            saved = reuse_prefix[index]
            order = saved.get("source_order")
            if order is None and len(sources) == 1:
                order = list(saved.get("inputs", {}))
            if ("error" in saved or "output" not in saved or order != list(sources) or
                    ("effective_parameters" in saved and saved["effective_parameters"] != entry.get("effective_parameters")) or
                    any(json.dumps(saved.get(key), sort_keys=True) != json.dumps(entry.get(key), sort_keys=True)
                        for key in ("id", "op", "arg", "inputs", "parameters", *STRUCTURE_FIELDS, "example_count"))):
                raise ValueError(f"Frozen trace does not match step {step['id']}")
            value = saved["output"]
            values[step["id"]] = value
            flags = {key: saved[key] for key in ("skipped", "calls", "revision") if key in saved}
            if "when" in step and not saved.get("reused"):
                flags.setdefault("skipped", False)
            trace.append({**entry, **flags, "output": value, "reused": True, "elapsed_seconds": 0.0})
            index += 1
            continue

        if revision is not None and index == writer_index:
            entry["revision"] = {**revision, "previous_trace": previous_trace}

        def fail(reason, cause=None):
            entry.update(error=reason, elapsed_seconds=round(time.monotonic() - step_start, 6))
            raise PipelineExecutionError(step["id"], reason, [*trace, entry], usage,
                                         round(time.monotonic() - started, 6)) from cause

        async def ask(inputs, sample=None):
            payload = {"instruction": arg, "sources": inputs}
            if "revision" in entry:
                payload["revision"] = revision
            if sample is not None:
                payload["sample"] = sample
            if "examples" in step:
                payload["examples"] = step["examples"]
            if "parameters" in step:
                if not hasattr(call, "task_with_parameters"):
                    raise ValueError("TASK executor does not support step parameters")
                return await call.task_with_parameters(payload, step["parameters"])
            return await call("TASK", payload)

        def account(result):
            cost = getattr(result, "usage", {"calls": 1})
            bounds = cost.get("estimated_cost_range_usd")
            total = usage.get("estimated_cost_range_usd")
            if bounds is None:
                usage.pop("estimated_cost_range_usd", None)
            elif total is not None:
                for key in ("min", "max"):
                    total[key] += bounds[key]
            for key in ("calls", "input_tokens", "output_tokens"):
                usage[key] += cost.get(key, 0)
            if not isinstance(result, dict) or "output" not in result:
                fail("TASK response must contain output")
            return result["output"]

        when = step.get("when")
        if when is not None:
            try:
                held = _expression(when["test"]).search(values[when["on"]])
            except (JMESPathError, ValueError, TypeError, RecursionError) as err:
                fail(f"when.test could not be evaluated: {err}", err)
            # JMESPath truth: false, null, and empty strings, arrays or objects do not hold.
            if held is None or held is False or held in ("", [], {}):
                value = values[when["else"]]
                values[step["id"]] = value
                entry.update(output=value, skipped=True, calls=0,
                             elapsed_seconds=round(time.monotonic() - step_start, 6))
                trace.append(entry)
                index += 1
                continue

        batches = [sources]
        if "each" in step:
            elements = sources[step["each"]]
            if not isinstance(elements, list) or len(elements) > MAX_FANOUT:
                fail(f"each needs a list of at most {MAX_FANOUT} elements")
            batches = [{**sources, step["each"]: element} for element in elements]
        if op == "llm":
            repeats = step.get("samples")
            requests = ([ask(sources, number + 1) for number in range(repeats)] if repeats
                        else [ask(inputs) for inputs in batches])
            try:
                replies = await asyncio.gather(*requests)
            except BudgetExceeded as err:
                if "each" in step and not repeats:
                    err.fanout = {"step": step["id"], "needed": len(batches)}
                if revision is not None:
                    entry.update(error=str(err), calls=0, elapsed_seconds=round(time.monotonic() - step_start, 6))
                    err.trace = [*trace, entry]
                    err.usage = usage
                    err.elapsed_seconds = round(time.monotonic() - started, 6)
                raise
            outputs = [account(reply) for reply in replies]
            if "each" in step or repeats:
                entry["calls"] = len(replies)
        else:
            try:
                if op == "code":
                    rows = await run_calls(arg, [list(inputs.values()) for inputs in batches]) if batches else []
                    failed = next((row["error"] for row in rows if "error" in row), None)
                    if failed is not None:
                        if (revision is None and writer_index is not None and writer_index >= len(reuse_prefix)
                                and index > writer_index and not trace[writer_index].get("skipped")
                                and step["id"] in steps[writer_index]["revise_on_rejection"]
                                and failed.startswith(("ValueError: ", "KeyError: "))):
                            reason = f"code failed: {failed}"
                            entry.update(error=reason, elapsed_seconds=round(time.monotonic() - step_start, 6))
                            previous_trace = [*trace[writer_index:], entry]
                            revision = {"previous_output": trace[writer_index]["output"],
                                        "check": step["id"], "reason": reason}
                            for previous in trace[writer_index:]:
                                del values[previous["id"]]
                            del trace[writer_index:]
                            index = writer_index
                            continue
                        raise ValueError(f"code failed: {failed}")
                    outputs = [row["ok"] for row in rows]
                else:
                    outputs = [_tool(op, arg, list(inputs.values())) for inputs in batches]
            except (ValueError, TypeError, ArithmeticError) as err:
                entry.update(error=str(err), elapsed_seconds=round(time.monotonic() - step_start, 6))
                trace.append(entry)
                raise PipelineExecutionError(step["id"], str(err), trace, usage,
                                             round(time.monotonic() - started, 6)) from err
        value = outputs if "each" in step or step.get("samples") else outputs[0]
        values[step["id"]] = value
        entry.update(output=value, elapsed_seconds=round(time.monotonic() - step_start, 6))
        trace.append(entry)
        index += 1
    return {"output": value, "trace": trace, "usage": usage,
            "elapsed_seconds": round(time.monotonic() - started, 6)}
