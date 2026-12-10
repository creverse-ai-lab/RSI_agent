"""Learn a small set of advisory assertions from independently labeled exact outputs."""

import itertools
import json

from .reliability import same_output

MAX_PROPOSALS = 8
MAX_PATH_PARTS = 12
MAX_KEYS = 64
MAX_FIELD_LENGTH = 256
MAX_PROMPT_BYTES = 48 * 1024
MISSING = object()


def _valid_text(value):
    return isinstance(value, str) and len(value) <= MAX_FIELD_LENGTH


def _valid_path(value):
    return (isinstance(value, list) and len(value) <= MAX_PATH_PARTS
            and all(_valid_text(part) or (type(part) is int and 0 <= part <= 2**31 - 1)
                    for part in value))


def _normalize(check):
    """A supported check, with its optional concept description kept apart from what is executed."""
    if not isinstance(check, dict):
        return None
    concept = check.get("concept")
    if concept is not None and not (_valid_text(concept) and concept.strip()):
        return None
    core = _normalize_core({key: value for key, value in check.items() if key != "concept"})
    if core is None or concept is None:
        return core
    return {**core, "concept": concept.strip()}


def _core(check):
    return {key: value for key, value in check.items() if key != "concept"}


def _normalize_core(check):
    op = check.get("op")
    if op == "keys" and check.keys() == {"op", "keys"}:
        keys = check["keys"]
        if (isinstance(keys, list) and len(keys) <= MAX_KEYS and all(map(_valid_text, keys))
                and len(set(keys)) == len(keys)):
            return {"op": op, "keys": sorted(keys)}
    elif op == "equals" and check.keys() == {"op", "out", "source"}:
        if _valid_path(check["out"]) and _valid_path(check["source"]):
            return check
    elif op in ("exists", "nonnull") and check.keys() == {"op", "out"} and _valid_path(check["out"]):
        return check
    return None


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


def _proposal_payload(guide, design, dev):
    payload = {"guide": guide, "design": [], "development": []}
    if _size(payload) > MAX_PROMPT_BYTES:
        return None
    size = _size(payload)
    # Include a complete contrast or omit it. Selection still validates against all labels.
    for field, rows in (("development", dev), ("design", design)):
        for row in rows:
            row_size = _size(row) + 2
            if size + row_size <= MAX_PROMPT_BYTES:
                payload[field].append(row)
                size += row_size
    return payload if payload["development"] else None


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


async def learn_regression_checks(call, guide, design, dev, runs):
    """Propose once, then retain the smallest subset that detects every coverable mismatch."""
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

    payload = _proposal_payload(guide, design_rows, mismatches)
    if payload is None:
        return {**result, "status": "unavailable", "reason": "proposal payload limit"}
    try:
        reply = await call("REGRESSION_CHECKS", payload)
    except (ValueError, RuntimeError, OSError) as error:
        return {**result, "status": "unavailable", "reason": str(error)}
    if not isinstance(reply, dict) or not isinstance(reply.get("checks"), list):
        return {**result, "status": "unavailable", "reason": "invalid proposal response"}

    candidates, coverage = [], []
    for proposal in reply["checks"][:MAX_PROPOSALS]:
        check = _normalize(proposal)
        # Two descriptions of the same executable check are one candidate.
        if check is None or _core(check) in [_core(row) for row in candidates]:
            continue
        if not all(_passes(check, row["input"], row["expected"]) for row in positive):
            continue
        caught = {index for index, row in enumerate(mismatches)
                  if not _passes(check, row["input"], row["failed_output"])}
        if caught:
            candidates.append(check)
            coverage.append(caught)

    if not candidates:
        return {**result, "reason": "no valid checks caught a mismatch without rejecting a labeled expected output"}

    target = set().union(*coverage)
    subsets = (subset for size in range(1, len(coverage) + 1)
               for subset in itertools.combinations(range(len(coverage)), size))
    chosen = next(subset for subset in subsets if set().union(*(coverage[i] for i in subset)) == target)
    return {**result, "status": "learned", "covered_mismatches": len(target),
            "checks": [{"check_id": f"regression-{number}", **candidates[index]}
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
