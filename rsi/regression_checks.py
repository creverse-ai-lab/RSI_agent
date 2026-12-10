"""Learn a small set of advisory assertions from independently labeled exact outputs.

The allowed assertions form a closed set: the exact top-level output keys, an output value copied from an
input path, an output path that exists, and an output path that is not null. Every assertion of that set
that holds on all accepted outputs is enumerated here, so no model is asked to propose one. Selection
follows SPADE: an assertion may not fail on any accepted output, and the smallest subset that still
catches every observed mismatch is kept.
"""

import itertools
import json
from itertools import islice

from .reliability import same_output

MAX_PATH_PARTS = 12
MAX_KEYS = 64
MAX_FIELD_LENGTH = 256
MAX_PATHS = 256
MAX_EXACT_COVER = 16
MISSING = object()
ORDER = {"keys": 0, "equals": 1, "nonnull": 2, "exists": 3}


def _valid_text(value):
    return isinstance(value, str) and len(value) <= MAX_FIELD_LENGTH


def _lookup(value, path):
    for part in path:
        if isinstance(part, str) and isinstance(value, dict):
            value = value.get(part, MISSING)
        elif type(part) is int and isinstance(value, list) and 0 <= part < len(value):
            value = value[part]
        else:
            return MISSING
    return value


def _passes(check, case_input, output):
    op = check["op"]
    if op == "keys":
        return isinstance(output, dict) and output.keys() == set(check["keys"])
    value = _lookup(output, check["out"])
    if value is MISSING:
        return False
    if op == "exists":
        return True
    if op == "nonnull":
        return value is not None
    source = _lookup(case_input, check["source"])
    return source is not MISSING and same_output(value, source)


def _has_output(run):
    return "output" in run and not run.get("error") and not run.get("execution_error")


def _key(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _paths(value, prefix=(), depth=0):
    """Every path inside a JSON value, the whole value first."""
    yield list(prefix), value
    if depth >= MAX_PATH_PARTS:
        return
    if isinstance(value, dict):
        for key in sorted(value):
            if _valid_text(key):
                yield from _paths(value[key], (*prefix, key), depth + 1)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _paths(item, (*prefix, index), depth + 1)


def _show(path):
    return "/" + "/".join(map(str, path)) if path else "the whole value"


def _concept(check):
    op = check["op"]
    if op == "keys":
        return "The output has exactly the keys " + ", ".join(check["keys"]) + "."
    if op == "equals":
        return f"The output value at {_show(check['out'])} equals the input value at {_show(check['source'])}."
    if op == "nonnull":
        return f"The output value at {_show(check['out'])} exists and is not null."
    return f"The output value at {_show(check['out'])} exists."


def candidate_checks(positive):
    """Every allowed assertion that holds on all accepted outputs, simplest first."""
    outputs = [row["expected"] for row in positive]
    inputs = [row["input"] for row in positive]
    first = outputs[0]
    checks = []
    if (isinstance(first, dict) and len(first) <= MAX_KEYS and all(map(_valid_text, first))
            and all(isinstance(output, dict) and output.keys() == first.keys() for output in outputs)):
        checks.append({"op": "keys", "keys": sorted(first)})
    sources = {}
    for path, value in islice(_paths(inputs[0]), MAX_PATHS):
        sources.setdefault(_key(value), []).append(path)
    for path, _ in islice(_paths(first), MAX_PATHS):
        values = [_lookup(output, path) for output in outputs]
        if any(value is MISSING for value in values):
            continue
        if path:
            checks.append({"op": "exists", "out": path})
        if all(value is not None for value in values):
            checks.append({"op": "nonnull", "out": path})
        # A copy is evidenced only when the copied value varies across the accepted outputs;
        # a constant that happens to appear in the input is a coincidence.
        if len({_key(value) for value in values}) < 2:
            continue
        for source in sources.get(_key(values[0]), []):
            copied = [_lookup(case_input, source) for case_input in inputs[1:]]
            if all(value is not MISSING and same_output(value, expected)
                   for value, expected in zip(copied, values[1:])):
                checks.append({"op": "equals", "out": path, "source": source})
    return sorted(checks, key=lambda c: (ORDER[c["op"]], len(c.get("out", [])), len(c.get("source", [])), _key(c)))


def _smallest_cover(coverage):
    """Indices of the fewest checks that together catch every catchable mismatch."""
    target = set().union(*coverage)
    unique = []
    for index, caught in enumerate(coverage):
        # Equal coverage keeps the simplest check, which comes first.
        if all(coverage[other] != caught for other in unique):
            unique.append(index)
    useful = [i for i in unique if not any(coverage[i] < coverage[j] for j in unique)]
    if len(useful) <= MAX_EXACT_COVER:
        for size in range(1, len(useful) + 1):
            for subset in itertools.combinations(useful, size):
                if set().union(*(coverage[i] for i in subset)) == target:
                    return list(subset)
    chosen, covered = [], set()
    while covered != target:
        best = max(useful, key=lambda i: (len(coverage[i] - covered), -i))
        chosen.append(best)
        covered |= coverage[best]
    return sorted(chosen)


def learn_regression_checks(design, dev, runs):
    """Enumerate the assertions the accepted outputs support and keep the smallest set that catches the mismatches."""
    design_rows = [{"input": case["input"], "expected": case["expected"]} for case in design]
    dev_rows = [{"input": case["input"], "expected": case["expected"]} for case in dev]
    mismatches = []
    for case, row in zip(dev, dev_rows):
        run = runs.get(case["id"], {})
        if _has_output(run) and not same_output(row["expected"], run["output"]):
            mismatches.append({**row, "failed_output": run["output"]})

    positive = design_rows + dev_rows
    result = {"status": "no_checks", "checks": [], "labeled_accepted": len(positive),
              "observed_mismatches": len(mismatches), "covered_mismatches": 0}
    if not mismatches:
        return {**result, "reason": "no observed development mismatches"}

    candidates, coverage = [], []
    for check in candidate_checks(positive):
        caught = {index for index, row in enumerate(mismatches)
                  if not _passes(check, row["input"], row["failed_output"])}
        if caught:
            candidates.append(check)
            coverage.append(caught)
    if not candidates:
        return {**result, "reason": "no allowed check holds on every accepted output and catches a mismatch"}

    chosen = _smallest_cover(coverage)
    return {**result, "status": "learned", "covered_mismatches": len(set().union(*coverage)),
            "checks": [{"check_id": f"regression-{number}", **candidates[index], "concept": _concept(candidates[index])}
                       for number, index in enumerate(chosen, 1)]}


def regression_failures(checks, cases, runs):
    """Report missed assertions on successful outputs, independently of grading."""
    failures = {}
    for case in cases:
        case_id = case["id"]
        run = runs.get(case_id, {})
        if _has_output(run):
            missed = [check["check_id"] for check in checks if not _passes(check, case["input"], run["output"])]
            if missed:
                failures[case_id] = missed
    return failures
