"""Validate and run a versioned, declarative project pipeline."""
import json
import time

import jmespath
from jmespath.exceptions import JMESPathError


OPS = {"llm", "select", "strip", "join", "replace", "expr"}


class PipelineExecutionError(ValueError):
    """A validated tool failed on this input; completed and failing steps are retained."""

    def __init__(self, step_id, reason, trace, usage, elapsed_seconds):
        super().__init__(f"{step_id}: {reason}")
        self.step_id = step_id
        self.trace = trace
        self.usage = usage
        self.elapsed_seconds = elapsed_seconds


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
        if not isinstance(step, dict) or set(step) != {"id", "op", "arg", "sources"}:
            raise ValueError("each step must have id, op, arg and sources")
        step_id, op, arg, sources = (step[k] for k in ("id", "op", "arg", "sources"))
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
        available.add(step_id)
    return pipeline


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
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    started = time.monotonic()
    if len(reuse_prefix) >= len(pipeline["steps"]):
        raise ValueError("A frozen prefix must leave a new step to execute")
    for index, step in enumerate(pipeline["steps"]):
        op, arg = step["op"], step["arg"]
        sources = {name: values[name] for name in step["sources"]}
        step_start = time.monotonic()
        entry = {"id": step["id"], "op": op, "arg": arg, "inputs": sources, "source_order": list(sources)}
        if index < len(reuse_prefix):
            saved = reuse_prefix[index]
            order = saved.get("source_order")
            if order is None and len(sources) == 1:
                order = list(saved.get("inputs", {}))
            if ("error" in saved or "output" not in saved or order != list(sources) or
                    any(json.dumps(saved.get(key), sort_keys=True) != json.dumps(entry[key], sort_keys=True)
                        for key in ("id", "op", "arg", "inputs"))):
                raise ValueError(f"Frozen trace does not match step {step['id']}")
            value = saved["output"]
            values[step["id"]] = value
            trace.append({**entry, "output": value, "reused": True, "elapsed_seconds": 0.0})
            continue
        if op == "llm":
            result = await call("TASK", {"instruction": arg, "sources": sources})
            if not isinstance(result, dict) or "output" not in result:
                raise ValueError("TASK response must contain output")
            value = result["output"]
            cost = getattr(result, "usage", {"calls": 1})
            for key in usage:
                usage[key] += cost.get(key, 0)
        else:
            try:
                value = _tool(op, arg, list(sources.values()))
            except (ValueError, TypeError, ArithmeticError) as err:
                entry.update(error=str(err), elapsed_seconds=round(time.monotonic() - step_start, 6))
                trace.append(entry)
                raise PipelineExecutionError(step["id"], str(err), trace, usage,
                                             round(time.monotonic() - started, 6)) from err
        values[step["id"]] = value
        entry.update(output=value, elapsed_seconds=round(time.monotonic() - step_start, 6))
        trace.append(entry)
    return {"output": value, "trace": trace, "usage": usage,
            "elapsed_seconds": round(time.monotonic() - started, 6)}
