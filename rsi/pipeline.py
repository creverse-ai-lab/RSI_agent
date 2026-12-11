"""Validate and run a versioned, declarative project pipeline.

A step applies one op to its sources. Three optional fields change how the op is scheduled:
`when` runs it only if a condition holds (otherwise an earlier value passes through),
`each` applies it to every element of one list source, and `samples` repeats an llm step.
An llm step may also carry `examples`: worked inputs and outputs of that same step.
"""
import asyncio
import json
import time
from functools import lru_cache

import jmespath
from jmespath.exceptions import JMESPathError

from .model import step_parameters
from .sandbox import check_source, check_tests, run_calls


OPS = {"llm", "select", "strip", "join", "replace", "expr", "code"}
STEP_OPTIONS = {"parameters", "when", "each", "samples", "tests", "examples"}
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
        available.add(step_id)
    return pipeline


def dependencies(step):
    """Every earlier value a step can read, including its condition and pass-through value."""
    when = step.get("when")
    return [*step["sources"], *([when["on"], when["else"]] if when else [])]


def step_shape(step):
    """A step as its op and scheduling fields, with none of the project's text: "code + when, tests"."""
    extras = [key for key in ("when", "each", "samples", "examples", "tests") if key in step]
    return step["op"] + (" + " + ", ".join(extras) if extras else "")


STRUCTURE_FIELDS = ("when", "each", "samples")


def pipeline_structure(pipeline):
    """What a structure lock keeps fixed: the steps in order, each with its id, op, sources and scheduling.

    A step's arg (prompt text, code body, expression), its examples, its tests and its model parameters are
    content, not structure, and stay editable.
    """
    return [{"id": step["id"], "op": step["op"], "sources": list(step["sources"]),
             **{key: step[key] for key in STRUCTURE_FIELDS if key in step}} for step in pipeline["steps"]]


def structure_locked(spec):
    return spec.get("pipeline_form") == "preserve"


def llm_calls(step):
    """Lower bound of TASK requests one execution of this step makes."""
    return step.get("samples", 1) if step["op"] == "llm" else 0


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
    if len(reuse_prefix) > len(pipeline["steps"]):
        raise ValueError("A frozen prefix cannot exceed the candidate pipeline")
    for index, step in enumerate(pipeline["steps"]):
        op, arg = step["op"], step["arg"]
        sources = {name: values[name] for name in step["sources"]}
        step_start = time.monotonic()
        entry = {"id": step["id"], "op": op, "arg": arg, "inputs": sources, "source_order": list(sources)}
        if "parameters" in step:
            entry["parameters"] = step["parameters"]
        elif op == "llm" and isinstance(getattr(call, "default_parameters", None), dict):
            entry["effective_parameters"] = getattr(call, "role_parameters", {}).get("TASK", call.default_parameters)
        for key in ("when", "each", "samples"):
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
                        for key in ("id", "op", "arg", "inputs", "parameters", "when", "each", "samples", "example_count"))):
                raise ValueError(f"Frozen trace does not match step {step['id']}")
            value = saved["output"]
            values[step["id"]] = value
            flags = {key: saved[key] for key in ("skipped", "calls") if key in saved}
            if "when" in step and not saved.get("reused"):
                flags.setdefault("skipped", False)
            trace.append({**entry, **flags, "output": value, "reused": True, "elapsed_seconds": 0.0})
            continue

        def fail(reason, cause=None):
            entry.update(error=reason, elapsed_seconds=round(time.monotonic() - step_start, 6))
            raise PipelineExecutionError(step["id"], reason, [*trace, entry], usage,
                                         round(time.monotonic() - started, 6)) from cause

        async def ask(inputs, sample=None):
            payload = {"instruction": arg, "sources": inputs}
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
                continue

        batches = [sources]
        if "each" in step:
            elements = sources[step["each"]]
            if not isinstance(elements, list) or len(elements) > MAX_FANOUT:
                fail(f"each needs a list of at most {MAX_FANOUT} elements")
            batches = [{**sources, step["each"]: element} for element in elements]
        if op == "llm":
            repeats = step.get("samples")
            if repeats:
                replies = await asyncio.gather(*(ask(sources, number + 1) for number in range(repeats)))
            else:
                replies = await asyncio.gather(*(ask(inputs) for inputs in batches))
            outputs = [account(reply) for reply in replies]
            if "each" in step or repeats:
                entry["calls"] = len(replies)
        else:
            try:
                if op == "code":
                    rows = await run_calls(arg, [list(inputs.values()) for inputs in batches]) if batches else []
                    failed = next((row["error"] for row in rows if "error" in row), None)
                    if failed is not None:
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
    return {"output": value, "trace": trace, "usage": usage,
            "elapsed_seconds": round(time.monotonic() - started, 6)}
