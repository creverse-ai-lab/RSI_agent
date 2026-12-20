"""Compare two R9 selectors on identical saved outputs and audit their locked decisions."""
import asyncio
import hashlib
import json
from collections import Counter
from copy import deepcopy

from .model import BudgetExceeded
from .reliability import check_grade, grade_error, grade_output, readiness, semantic_spec


def _fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def freeze_development_pool(dev, arms):
    """Snapshot only actual outputs of the supplied development cases, including ungraded outputs."""
    pool = []
    for case in dev:
        row = {k: case[k] for k in ("id", "source_id", "input", "expected") if k in case}
        outputs = {}
        for arm, data in arms.items():
            run = data["runs"].get(case["id"], {})
            if "output" in run and "execution_error" not in run:
                outputs[arm] = run["output"]
        pool.append({**row, "outputs": outputs})
    return deepcopy(pool)


async def generate_control_pairs(call, spec, dev, selected_runs):
    """Generate one optional diagnostic pair, isolated from the observed candidate pool."""
    exact = spec["metric"] == "exact"
    # One generation plus two absolute judgments by each selector on a semantic pair.
    if call.remaining < (1 if exact else 5):
        return {"status": "skipped", "reason": "Insufficient remaining control budget", "pool": []}
    for case in dev:
        run = selected_runs.get(case["id"], {})
        if "output" not in run or "execution_error" in run:
            continue
        original = run["output"]
        try:
            reply = await call("CONTROL", {"guide": spec["guide"], "input": case["input"],
                                           "original_output": original})
            if reply.get("status") == "skip" and isinstance(reply.get("reason"), str) and reply["reason"].strip():
                return {"status": "skipped", "reason": reply["reason"], "case_id": case["id"], "pool": []}
            instruction = reply.get("modified_instruction")
            if (reply.get("status") != "pair" or not isinstance(instruction, str) or not instruction.strip()
                    or "output" not in reply):
                raise ValueError("A synthetic control must supply a changed instruction and a distinct output")
            if _fingerprint(reply["output"]) == _fingerprint(original):
                return {"status": "skipped", "reason": "Perturbation reproduced the original output",
                        "case_id": case["id"], "pool": []}
            # Stable blind IDs for human reannotation; a fixed position cannot reveal the perturbed arm.
            values = sorted((original, reply["output"]), key=_fingerprint)
            outputs = dict(zip(("a", "b"), values))
            row = {**{k: case[k] for k in ("id", "source_id", "input", "expected") if k in case},
                   "outputs": outputs}
            # Synthesis intent is never a label. Exact tasks have an independent comparison rule.
            if exact:
                row["labels"] = {k: "acceptable" if _fingerprint(v) == _fingerprint(case["expected"])
                                 else "unacceptable" for k, v in outputs.items()}
            return {"status": "generated", "pool": [row], "modified_instruction": instruction,
                    "generated_id": next(k for k, v in outputs.items() if _fingerprint(v) == _fingerprint(reply["output"])),
                    "label_source": "exact" if exact else "unlabeled"}
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
            return {"status": "error", "reason": str(error), "case_id": case["id"], "pool": []}
    return {"status": "skipped", "reason": "No observed development output", "pool": []}


def _public_rows(pool):
    if not isinstance(pool, list) or not pool:
        raise ValueError("Frozen pool must be a nonempty list of development cases")
    result, seen = [], set()
    for row in pool:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Frozen pool cases need a nonempty id")
        if row["id"] in seen or "input" not in row:
            raise ValueError("Frozen pool needs unique case IDs and an input per case")
        seen.add(row["id"])
        outputs = row.get("outputs")
        if not isinstance(outputs, dict) or any(not isinstance(k, str) or not k.strip() for k in outputs):
            raise ValueError("outputs must be an object keyed by nonempty candidate IDs")
        result.append({k: row[k] for k in ("id", "source_id", "input", "expected", "outputs") if k in row})
    return deepcopy(result)


def validate_frozen_pool(pool):
    """Validate labels and behavioral controls locally; neither enters the judging payload."""
    _public_rows(pool)
    for row in pool:
        ids = row["outputs"]
        labels = row.get("labels", {})
        if (not isinstance(labels, dict) or set(labels) - ids.keys()
                or any(label not in ("acceptable", "unacceptable", "unknown") for label in labels.values())):
            raise ValueError("labels must map existing outputs to acceptable, unacceptable or unknown")
        by_value = {}
        for key, label in labels.items():
            existing = by_value.setdefault(_fingerprint(ids[key]), set())
            existing.add(label)
            if {"acceptable", "unacceptable"} <= existing:
                raise ValueError("Identical frozen outputs have conflicting independent labels")
        controls = row.get("checks", [])
        if not isinstance(controls, list):
            raise ValueError("checks must be a list")
        for check in controls:
            if not isinstance(check, dict) or check.get("kind") not in ("MFT", "INV", "DIR"):
                raise ValueError("CheckList kind must be MFT, INV or DIR")
            kind = check["kind"]
            fields = {"MFT": ("target",), "INV": ("before", "after"), "DIR": ("better", "worse")}[kind]
            if any(not isinstance(check.get(k), str) or check[k] not in ids for k in fields):
                raise ValueError("CheckList points to an unknown output")
            if len(fields) == 2 and check[fields[0]] == check[fields[1]]:
                raise ValueError("Paired CheckList controls require different output IDs")
            if kind == "MFT" and type(check.get("acceptable")) is not bool:
                raise ValueError("MFT needs a boolean acceptable label")
            if "criterion_id" in check and (not isinstance(check["criterion_id"], str) or not check["criterion_id"].strip()):
                raise ValueError("criterion_id must be a nonempty string")


def _select(outputs, grades):
    """Select on readiness, then scalar score. Tied distinct outputs and partial panels abstain."""
    if not outputs:
        return {"status": "empty", "selected": []}
    if any("error" in grade or grade["score"] is None for grade in grades.values()):
        return {"status": "incomplete", "selected": []}
    priority = {"ready": 2, "edit": 1, "invalid": 0}
    ranks = {key: (priority[readiness(grade)], grade["score"]) for key, grade in grades.items()}
    high = max(ranks.values())
    top = sorted(key for key, r in ranks.items() if r == high)
    if len({_fingerprint(outputs[key]) for key in top}) > 1:
        return {"status": "tie", "selected": [], "tied": top}
    distinct = len({_fingerprint(v) for v in outputs.values()})
    return {"status": "chosen" if distinct > 1 else "single_output", "selected": top}


def grading_requests(spec, pool):
    """Requests select_frozen_pool sends for these rows: a reference and a current grade per distinct output."""
    if spec.get("metric") == "exact":
        return 0
    return 2 * sum(len({_fingerprint(output) for output in row["outputs"].values()}) for row in pool)


async def select_frozen_pool(call, spec, pool):
    """Lock both blinded arms before independent labels or expected control outcomes are read."""
    cases = _public_rows(pool)
    pool_id = _fingerprint(cases)
    spec = deepcopy(spec)
    exact = spec["metric"] == "exact"
    if exact and any("expected" not in case for case in cases):
        raise ValueError("Exact pool cases need an expected output")

    async def assess(arm, case, output):
        try:
            if arm == "reference" and not exact:
                raw = await call("R9_reference", {"spec": semantic_spec(spec), "input": case["input"],
                                                 "expected": case.get("expected"), "output": output})
                grade = check_grade(raw)
                if "readiness" not in grade:
                    raise ValueError("Reference judge must give a readiness verdict")
                return grade
            return await grade_output(call, semantic_spec(spec) if arm == "reference" else spec, case, output)
        except Exception as error:
            return {**grade_error(error), **({"budget_exhausted": True} if isinstance(error, BudgetExceeded) else {})}

    panels = {"reference": {}, "current": {}}
    for case in cases:
        by_value = {}
        for candidate, output in case["outputs"].items():
            by_value.setdefault(_fingerprint(output), []).append(candidate)
        # Interleave reference and current calls. Both use the run's shared Azure concurrency/budget.
        jobs = [(keys, arm) for keys in by_value.values() for arm in panels]
        replies = await asyncio.gather(*(assess(arm, case, case["outputs"][keys[0]]) for keys, arm in jobs))
        grades = {arm: {} for arm in panels}
        for (keys, arm), reply in zip(jobs, replies):
            grades[arm].update(dict.fromkeys(keys, reply))
        for arm, panel in panels.items():
            scores = grades[arm]
            panel[case["id"]] = {**_select(case["outputs"], scores), "grades": scores}

    criterion_ids = sorted({item["id"] for field in ("requirements", "preferences", "rubric_additions", "scoring_sheet")
                            for item in spec.get(field, []) if isinstance(item, dict) and isinstance(item.get("id"), str)})
    return {"criterion_ids": criterion_ids, "pool_digest": pool_id, "spec_digest": _fingerprint(spec), "rubric_version": spec.get("rubric_version", 1),
            "metric": spec["metric"], "selectors": panels,
            "judge_variation": "same deterministic exact check" if exact else "reference vs current R9 prompt"}


def _outcome(outputs, labels, lock):
    if not outputs:
        return "no_outputs"
    values = [labels.get(k, "unknown") for k in outputs]
    if all(v == "unacceptable" for v in values):
        return "generation_miss"
    if lock["status"] == "single_output":
        return "no_alternative"
    if "acceptable" not in values:
        return "unknown"
    if lock["status"] != "chosen":
        return "abstained"
    selected = {labels.get(k, "unknown") for k in lock["selected"]}
    if "acceptable" in selected:
        return "selected_acceptable"
    if "unacceptable" in selected:
        return "selection_miss"
    return "unknown"


def _check(check, grades, criterion_ids, metric):
    def measure(key):
        grade = grades[key]
        if "error" in grade:
            return None
        if "criterion_id" in check:
            if metric == "exact" or check["criterion_id"] not in criterion_ids:
                return None
            for row in grade.get("assessments", []):
                if row["id"] == check["criterion_id"]:
                    return {"met": True, "unmet": False}.get(row["status"])
            if grade["score"] is None:
                return None
            return check["criterion_id"] not in grade["violations"]
        if grade["score"] is None:
            return None
        if check["kind"] == "MFT":
            return readiness(grade) == "ready"
        if check["kind"] == "INV":
            return (readiness(grade), grade["score"])
        return grade["score"]

    kind = check["kind"]
    if kind == "MFT":
        actual = measure(check["target"])
        passed = None if actual is None else actual == check["acceptable"]
    else:
        names = ("before", "after") if kind == "INV" else ("better", "worse")
        left, right = (measure(check[name]) for name in names)
        passed = None if left is None or right is None else (left == right if kind == "INV" else left > right)
    return {**check, "status": "inconclusive" if passed is None else "pass" if passed else "fail"}


def audit_frozen_pool(pool, locked):
    """Read independent labels only after selection, without calling a model or revising a choice."""
    if _fingerprint(_public_rows(pool)) != locked["pool_digest"]:
        raise ValueError("Cannot audit a different frozen candidate pool")
    validate_frozen_pool(pool)
    summary, cases = {}, {}
    for arm, panel in locked["selectors"].items():
        outcomes, controls, counts = Counter(), Counter(), Counter()
        for row in pool:
            key = row["id"]
            chosen = panel[key]
            supplied = row.get("labels", {})
            # An identical saved output is one observation even when several arms emitted it.
            known = {_fingerprint(row["outputs"][k]): v for k, v in supplied.items() if v != "unknown"}
            labels = {key: known.get(_fingerprint(value), "unknown") for key, value in row["outputs"].items()}
            outcome = _outcome(row["outputs"], labels, chosen)
            outcomes[outcome] += 1
            checks = [_check(check, chosen["grades"], locked["criterion_ids"], locked["metric"]) for check in row.get("checks", [])]
            controls.update(c["status"] for c in checks)
            measured = set()
            for candidate, grade in chosen["grades"].items():
                value_id = _fingerprint(row["outputs"][candidate])
                if value_id in measured:
                    continue
                measured.add(value_id)
                label = labels.get(candidate, "unknown")
                counts["outputs"] += 1
                if label == "unknown":
                    continue
                counts["labeled"] += 1
                if "error" in grade or grade["score"] is None:
                    continue
                counts["judged_labeled"] += 1
                ok = label == "acceptable"
                accept = readiness(grade) == "ready"
                counts["labeled_good" if ok else "labeled_bad"] += 1
                counts["false_accepts"] += int(accept and not ok)
                counts["false_rejects"] += int(not accept and ok)
            record = cases.setdefault(key, {"source_id": row.get("source_id", key)})
            record[arm] = {"selection": chosen["selected"], "selection_status": chosen["status"],
                           "outcome": outcome, "checks": checks}
        def rate(numerator, denominator):
            return counts[numerator] / counts[denominator] if counts[denominator] else None
        summary[arm] = {"cases": len(pool), "outcomes": dict(outcomes), "controls": dict(controls),
                        "counts": dict(counts), "audit_coverage": rate("judged_labeled", "outputs"),
                        "false_accept_rate": rate("false_accepts", "labeled_bad"),
                        "false_reject_rate": rate("false_rejects", "labeled_good")}
    changed, improved, regressed, scorable = 0, 0, 0, 0
    scored = {"selected_acceptable", "selection_miss"}
    for record in cases.values():
        reference, current = record["reference"], record["current"]
        if reference["selection"] != current["selection"]:
            changed += 1
        if reference["outcome"] in scored and current["outcome"] in scored:
            scorable += 1
            improved += int(reference["outcome"] == "selection_miss" and current["outcome"] == "selected_acceptable")
            regressed += int(reference["outcome"] == "selected_acceptable" and current["outcome"] == "selection_miss")
    paired = {"cases_total": len(cases), "selection_changed": changed, "both_independently_scored": scorable,
              "current_improved": improved, "current_regressed": regressed,
              "accuracy_delta": (improved - regressed) / scorable if scorable else None}
    return {"pool_digest": locked["pool_digest"], "spec_digest": locked["spec_digest"],
            "cases": cases, "summary": summary, "paired": paired}


async def compare_frozen_pool(call, spec, pool):
    validate_frozen_pool(pool)
    locked = await select_frozen_pool(call, spec, pool)
    return {"locked": locked, "audit": audit_frozen_pool(pool, locked)}
