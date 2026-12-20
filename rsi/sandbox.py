"""Run a pipeline `code` step: a restricted, deterministic Python function in a separate process."""
import ast
import asyncio
import json
import subprocess
import sys
from functools import lru_cache

MAX_SOURCE = 8000
TIMEOUT_SECONDS = 5
MAX_OUTPUT_BYTES = 1_000_000
MAX_MEMORY_BYTES = 1 << 30
MODULES = frozenset(["re", "json", "math", "string", "unicodedata", "collections", "itertools",
                     "functools", "difflib", "statistics", "textwrap", "decimal", "fractions", "operator"])
BUILTINS = ("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset",
            "int", "isinstance", "len", "list", "map", "max", "min", "ord", "chr", "pow", "range", "repr",
            "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "format",
            "iter", "next", "ascii", "bin", "hex", "oct",
            "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "Exception",
            "ArithmeticError", "LookupError", "StopIteration", "OverflowError", "AttributeError",
            "RuntimeError", "AssertionError", "NotImplementedError", "RecursionError", "UnicodeError",
            "True", "False", "None")
_FORBIDDEN_NODES = (ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await,
                    ast.Global, ast.Nonlocal, ast.With, ast.Yield, ast.YieldFrom)


class CodeStepError(ValueError):
    """The source is outside the supported subset or failed on this input."""


def check_source(source, arity=None):
    """Statically accept only a pure `run` function over JSON values. Returns its positional arity."""
    if not isinstance(source, str) or not source.strip() or len(source) > MAX_SOURCE:
        raise CodeStepError(f"code.arg must be Python source of at most {MAX_SOURCE} characters")
    count = _checked_arity(source)
    if arity is not None and count != arity:
        raise CodeStepError(f"run takes {count} parameters but the step has {arity} sources")
    return count


@lru_cache(maxsize=256)
def _checked_arity(source):
    """Every execution validates its pipeline, so an accepted source is parsed only the first time."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as err:
        raise CodeStepError(f"code.arg is not valid Python: {err}") from None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        raise CodeStepError("code.arg may contain only imports, constants and function definitions at top level")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise CodeStepError(f"code.arg uses an unsupported construct: {type(node).__name__}")
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else [""]
        else:
            names = None
        if names is not None and any(name.split(".")[0] not in MODULES or "." in name for name in names):
            raise CodeStepError(f"code.arg may import only: {', '.join(sorted(MODULES))}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise CodeStepError("code.arg may not read private or dunder attributes")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise CodeStepError("code.arg may not use dunder names")
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            args = node.args
            if any(a.arg.startswith("__") for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]):
                raise CodeStepError("code.arg may not use dunder names")
    runs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
    if len(runs) != 1:
        raise CodeStepError("code.arg must define exactly one top-level function named run")
    args = runs[0].args
    if args.vararg or args.kwarg or args.kwonlyargs or args.defaults:
        raise CodeStepError("run must take one plain positional parameter for each source")
    return len(args.posonlyargs) + len(args.args)


_RUNNER = r"""
import builtins, json, sys
MODULES = frozenset(%(modules)r)
NAMES = %(names)r
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (%(cpu)d, %(cpu)d))
    for limit, value in ((getattr(resource, "RLIMIT_NOFILE", None), 16),
                         (getattr(resource, "RLIMIT_AS", None), %(memory)d),
                         (getattr(resource, "RLIMIT_DATA", None), %(memory)d)):
        if limit is not None:
            try:
                resource.setrlimit(limit, (value, value))
            except (ValueError, OSError):
                pass
except Exception:
    pass
request = json.loads(sys.stdin.read())
real_import = builtins.__import__
def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in MODULES:
        raise ImportError("module is not available to a code step: " + name)
    return real_import(name, globals, locals, fromlist, level)
safe = {name: getattr(builtins, name) for name in NAMES if hasattr(builtins, name)}
safe["__import__"] = limited_import
scope = {"__builtins__": safe, "__name__": "code_step"}
results = []
try:
    exec(compile(request["source"], "<code step>", "exec"), scope)
    for arguments in request["calls"]:
        try:
            value = scope["run"](*arguments)
            json.dumps(value, allow_nan=False)
            results.append({"ok": value})
        except BaseException as err:
            results.append({"error": type(err).__name__ + ": " + str(err)[:500]})
    reply = {"results": results}
except BaseException as err:
    reply = {"fatal": type(err).__name__ + ": " + str(err)[:500]}
sys.stdout.write(json.dumps(reply, allow_nan=False))
"""


def _command():
    script = _RUNNER % {"modules": sorted(MODULES), "names": BUILTINS, "cpu": TIMEOUT_SECONDS,
                        "memory": MAX_MEMORY_BYTES}
    return [sys.executable, "-I", "-S", "-c", script]


def _request(source, calls):
    check_source(source)
    try:
        return json.dumps({"source": source, "calls": calls}, allow_nan=False).encode()
    except (TypeError, ValueError) as err:
        raise CodeStepError(f"code inputs must be JSON values: {err}") from None


def _results(stdout, returncode, count):
    if len(stdout) > MAX_OUTPUT_BYTES:
        raise CodeStepError("code output is too large")
    try:
        reply = json.loads(stdout)
    except ValueError:
        raise CodeStepError(f"code process ended without a result (exit {returncode})") from None
    if "fatal" in reply:
        raise CodeStepError(f"code could not be loaded: {reply['fatal']}")
    results = reply.get("results")
    if not isinstance(results, list) or len(results) != count:
        raise CodeStepError("code process returned an incomplete result")
    return results


async def run_calls(source, calls):
    request = _request(source, calls)
    process = await asyncio.create_subprocess_exec(
        *_command(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, env={}, cwd="/")
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(request), TIMEOUT_SECONDS + 2)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        raise CodeStepError(f"code did not finish within {TIMEOUT_SECONDS} seconds") from None
    return _results(stdout, process.returncode, len(calls))


@lru_cache(maxsize=256)
def _run_now(request, count):
    try:
        done = subprocess.run(_command(), input=request, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              env={}, cwd="/", timeout=TIMEOUT_SECONDS + 2)
        return json.dumps(_results(done.stdout, done.returncode, count))
    except (subprocess.TimeoutExpired, CodeStepError):
        return None


def run_calls_now(source, calls):
    """run_calls for a caller that cannot await, such as a request count. A failure is kept like an answer, because
    the count is asked again every round."""
    rows = _run_now(_request(source, calls), len(calls))
    if rows is None:
        raise CodeStepError("code did not produce a result")
    return json.loads(rows)


async def run_policy(source, offered):
    """Run one decision of a replaceable optimizer policy (v2). The caller checks the answer against the offer."""
    [reply] = await run_calls(source, [[offered]])
    if "error" in reply:
        raise CodeStepError(f"policy code failed: {reply['error']}")
    return reply["ok"]


def check_tests(tests, arity):
    """A code step's examples: each has the positional `args` and the `expected` JSON value."""
    if not isinstance(tests, list) or not 1 <= len(tests) <= 8:
        raise CodeStepError("code tests must list 1 to 8 examples")
    for test in tests:
        if (not isinstance(test, dict) or set(test) != {"args", "expected"}
                or not isinstance(test["args"], list) or len(test["args"]) != arity):
            raise CodeStepError("each code test needs args (one per source) and expected")
        try:
            json.dumps(test, allow_nan=False)
        except (TypeError, ValueError):
            raise CodeStepError("code tests must be JSON values") from None
    return tests


def test_failures(step, results):
    failures = []
    for index, (test, row) in enumerate(zip(step["tests"], results)):
        if "error" in row:
            failures.append({"step": step["id"], "test": index, "args": test["args"],
                             "expected": test["expected"], "error": row["error"]})
        elif json.dumps(row["ok"], sort_keys=True) != json.dumps(test["expected"], sort_keys=True):
            failures.append({"step": step["id"], "test": index, "args": test["args"],
                             "expected": test["expected"], "actual": row["ok"]})
    return failures


async def run_step_tests(pipeline, only=None):
    """Run the embedded examples of every code step (or the given step IDs). Returns the failures."""
    failures = []
    for step in pipeline["steps"]:
        if step["op"] != "code" or "tests" not in step or (only is not None and step["id"] not in only):
            continue
        results = await run_calls(step["arg"], [test["args"] for test in step["tests"]])
        failures.extend(test_failures(step, results))
    return failures


async def verify_new_code(before, after, *, require_tests=True):
    """Reject a pipeline whose new or changed code steps lack passing examples."""
    known = [step for step in before["steps"] if step["op"] == "code"] if before else []
    changed = [step for step in after["steps"] if step["op"] == "code" and step not in known]
    if require_tests:
        missing = [step["id"] for step in changed if "tests" not in step]
        if missing:
            raise CodeStepError(f"A new or changed code step needs tests: {', '.join(missing)}")
    failures = await run_step_tests(after, {step["id"] for step in changed})
    if failures:
        detail = json.dumps(failures[:3], ensure_ascii=False)[:1500]
        raise CodeStepError(f"code tests failed ({len(failures)}): {detail}")
