"""Check blind judgments against frozen outputs under a single rubric version."""
import asyncio
import hashlib
import json
import math

from .codechecks import check_candidate, compile_check, observe


READINESS = ("ready", "edit", "invalid", "unscorable")


def _text(row, name):
    if not isinstance(row, dict) or not isinstance(row.get(name), str) or not row[name].strip():
        raise ValueError(f"Missing nonempty {name}")
    return row[name].strip()


def _verification_digest(guide, requirement):
    payload = json.dumps([guide, requirement], sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


async def async_verify_checks(call, spec):
    """Freeze independent verification of proposals beyond the deterministic grammar."""
    if spec.get("research_features", {}).get("evalgen") is not True:
        return spec
    guide = spec.get("guide")
    proposals = {}
    for row in spec["requirements"]:
        key = _text(row, "id")
        if check_candidate(guide, row) and not compile_check(guide, row):
            proposals[key] = row
    verifications = {}
    if proposals:
        try:
            reply = await call("R1", {"mode": "verify_code_checks", "guide": guide,
                                      "requirements": list(proposals.values())})
        except (ValueError, RuntimeError, OSError) as error:
            return {**spec, "evalgen_verifications": {}, "evalgen_error": str(error)}
        rows = reply.get("verdicts") if isinstance(reply, dict) else None
        if isinstance(rows, list):
            seen = set()
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                    continue
                key = row["id"]
                if key in seen:
                    verifications.pop(key, None)
                    continue
                seen.add(key)
                reason = row.get("reason")
                if (key in proposals and row.keys() == {"id", "verdict", "reason"}
                        and row["verdict"] == "supported" and isinstance(reason, str)
                        and 0 < len(reason.strip()) <= 2000):
                    verifications[key] = {"digest": _verification_digest(guide, proposals[key]),
                                          "reason": reason.strip()}
    return {**spec, "evalgen_verifications": verifications}


def _routed_check(spec, key, requirement):
    guide = spec.get("guide")
    fast = compile_check(guide, requirement)
    if fast is not None:
        return fast, "guide_clause"
    candidate = check_candidate(guide, requirement)
    approval = spec.get("evalgen_verifications", {}).get(key)
    if (candidate is not None and isinstance(approval, dict)
            and approval.get("digest") == _verification_digest(guide, requirement)
            and isinstance(approval.get("reason"), str) and approval["reason"].strip()):
        return candidate, "r1_verification"
    return None, None


def build_scoring_sheet(spec):
    """Freeze task-specific questions and the rules for interpreting observations."""
    sheet = []
    for row in spec["requirements"]:
        if not isinstance(row, dict) or "scoring_rule" not in row:
            raise ValueError("R1 must supply a scoring_rule or an explicit null")
        sheet.append({"id": _text(row, "id"), "kind": "requirement", "question": _text(row, "question"),
                      "scoring_rule": None if row["scoring_rule"] is None else _text(row, "scoring_rule"),
                      "scope": row.get("applies_when", ""), "exceptions": row.get("exceptions", [])})
    for row in spec["preferences"]:
        preference = _text(row, "preference")
        # A preference the design cases confirmed repeatedly (rsi/contrast.py) is graded as a requirement. Every
        # check of a required violation reads the kind of the sheet item, so this is the one place that decides it.
        required = row.get("required") is True
        sheet.append({"id": _text(row, "id"), "kind": "requirement" if required else "preference",
                      "question": preference, "scoring_rule": preference, "scope": row.get("scope", ""),
                      "uncertainty": row.get("uncertainty", ""), **({"origin": "design_contrast"} if required else {})})
    if not sheet:
        sheet.append({"id": "REFERENCE", "kind": "requirement",
                      "question": "What required outcome do the provided guide or reference and the output establish?",
                      "scoring_rule": "Credit equivalence to the required result, allowing other valid outputs.",
                      "scope": "Only properties established by the supplied guide or reference."})
    for addition in spec.get("rubric_additions", []):
        row = {"id": addition["id"], "kind": "rubric", "question": addition["check"],
               "scoring_rule": addition["criterion"], "scope": addition["scope"]}
        target_id = addition.get("clarifies_id")
        if target_id:
            target = next((item for item in sheet if item["id"] == target_id), None)
            if target is None or target["scoring_rule"] is not None:
                raise ValueError("Rubric clarification must resolve an existing open scoring rule")
            target.setdefault("clarifications", []).append(row)
        else:
            sheet.append(row)
    ids = [item["id"] for item in sheet]
    if len(ids) != len(set(ids)):
        raise ValueError("Scoring sheet IDs must be unique")
    if spec.get("research_features", {}).get("evalgen") is True:
        sources = {row["id"].strip(): row for row in spec["requirements"]}
        for item in sheet:
            source = sources.get(item["id"], {})
            check, provenance = _routed_check(spec, item["id"], source)
            item["criterion_kind"] = "rule" if source.get("kind") == "rule" else "semantic"
            item["route"] = "executable" if check else "semantic"
            if check:
                item["code_check"] = check
                item["code_check_provenance"] = provenance
    return sheet


def check_grade(grade):
    if not isinstance(grade, dict) or "score" not in grade:
        raise ValueError("R9 must return a score field")
    value = grade["score"]
    gaps = grade.get("rubric_gaps", [])
    if not isinstance(gaps, list) or any(not isinstance(q, str) or not q.strip() for q in gaps):
        raise ValueError("rubric_gaps must be a list of concrete scoring questions")
    evidence_gaps = grade.get("evidence_gaps", [])
    if not isinstance(evidence_gaps, list) or any(not isinstance(q, str) or not q.strip() for q in evidence_gaps):
        raise ValueError("evidence_gaps must be a list of missing evidence questions")
    if not (value is None and (gaps or evidence_gaps)) and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("invalid R9 score")
    if not isinstance(grade.get("reason"), str) or not grade["reason"].strip():
        raise ValueError("R9 must give a reason")
    violations = grade.get("violations")
    if not isinstance(violations, list) or any(not isinstance(v, str) or not v.strip() for v in violations):
        raise ValueError("R9 must give a list of violation IDs")
    if "readiness" in grade:
        label = grade["readiness"]
        if label not in READINESS or (label == "unscorable") != (value is None):
            raise ValueError("R9 readiness must agree with the presence of a score")
    return grade


def validate_full_score_exception(spec):
    if "full_score_exception" in spec:
        quote = spec["full_score_exception"]
        guide = spec.get("guide", "")
        if not isinstance(quote, str) or not quote.strip() or not isinstance(guide, str) or quote not in guide:
            raise ValueError("full_score_exception must quote the project's grading guide")


class GradeValidationError(ValueError):
    """Replayable single-output validation failure, without the source input or candidate output."""

    def __init__(self, message, spec, reply, case_id):
        super().__init__(message)
        self.record = {
            "reason": message, "case_id": case_id, "rubric_version": spec.get("rubric_version", 1),
            "scoring_sheet": spec["scoring_sheet"], "full_score_exception": spec.get("full_score_exception"),
            "response_json": json.dumps(reply, ensure_ascii=False),
        }
        rows = reply.get("assessments") if isinstance(reply, dict) else None
        if isinstance(rows, list):
            unmet = [r.get("id") for r in rows if isinstance(r, dict) and r.get("status") == "unmet"]
            self.record["expected_violations"] = [item["id"] for item in spec["scoring_sheet"]
                                                 if item["kind"] != "preference" and item["id"] in unmet]


def grade_error(error):
    details = {"error": str(error)}
    if isinstance(error, GradeValidationError):
        details["grade_rejection"] = error.record
    return details


def _assessed_violations(grade, spec):
    sheet = spec["scoring_sheet"]
    requirements = {item["id"]: item for item in sheet}
    assessments = grade.get("assessments")
    if not isinstance(assessments, list):
        raise ValueError("R9 must assess every scoring sheet ID")
    seen, unmet, normalized = set(), set(), []
    for row in assessments:
        key = _text(row, "id")
        if key not in requirements or key in seen:
            raise ValueError(f"Unknown or duplicate assessment ID: {key}")
        seen.add(key)
        item = requirements[key]
        _text(row, "observation")
        status = _text(row, "status")
        if status not in ("met", "unmet", "cannot_assess", "not_applicable"):
            raise ValueError("Invalid criterion disposition")
        # Weighting, readiness and repeat checks read the row again: they must see the values checked here.
        row = {**row, "id": key, "status": status}
        normalized.append(row)
        if status == "cannot_assess":
            cause, question = _text(row, "cause"), _text(row, "question")
            row.update(cause=cause, question=question)
            if cause not in ("evidence", "policy"):
                raise ValueError("Abstention requires an evidence or policy cause")
            field = "evidence_gaps" if cause == "evidence" else "rubric_gaps"
            if item["kind"] != "preference" and question not in [q.strip() for q in grade[field]]:
                raise ValueError(f"Abstention question missing from {field}")
        needs_rule = item["scoring_rule"] is None and status in ("met", "unmet")
        if needs_rule or row.get("rule_id") is not None:
            if row.get("rule_id") not in [r["id"] for r in item.get("clarifications", [])]:
                raise ValueError(f"Missing or inapplicable clarification for {key}: {row.get('rule_id')}")
        if status == "unmet" and item["kind"] != "preference":
            unmet.add(key)
    if seen != set(requirements):
        raise ValueError("Missing scoring sheet assessment")
    grade["assessments"] = normalized
    if unmet and grade["readiness"] == "ready":
        raise ValueError("A required violation cannot be ready")
    if unmet and grade["score"] == 1 and not spec.get("full_score_exception"):
        raise ValueError("A required violation cannot receive full score on the default scale")
    if (grade["rubric_gaps"] or grade["evidence_gaps"]) and grade["score"] is not None:
        raise ValueError("Unresolved material questions cannot receive an absolute score")
    return [item["id"] for item in sheet if item["id"] in unmet]


def check_weights(rows, sheet):
    """Accept one finite, nonnegative weight for every scoring sheet ID, summing to 1."""
    ids = [item["id"] for item in sheet]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("weights must list an id and a weight for each scoring sheet criterion")
    keys = [row.get("id") for row in rows]
    if (any(not isinstance(k, str) for k in keys) or len(keys) != len(set(keys))
            or len(ids) != len(keys) or set(keys) != set(ids)):
        raise ValueError("weights must name every scoring sheet ID exactly once")
    values = [row.get("weight") for row in rows]
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values):
        raise ValueError("each weight must be a finite nonnegative number")
    if not math.isclose(sum(values), 1, abs_tol=1e-6):
        raise ValueError("weights must sum to 1")
    return dict(zip(keys, values))


async def item_weights(call, spec, explicit, examples, *, reserve=0):
    """Freeze the weights once: the person's own mapping when given, otherwise the design agent's proposal.

    One invalid proposal is asked for again, naming what was wrong, unless that takes one of the `reserve` requests
    the run still needs; a second invalid proposal is an error."""
    sheet = spec["scoring_sheet"]
    if explicit is not None:
        return check_weights([{"id": key, "weight": value} for key, value in explicit.items()]
                             if isinstance(explicit, dict) else None, sheet)
    from .model import BudgetExceeded, request_reserve
    criteria = [{key: item.get(key) for key in ("id", "kind", "question", "scoring_rule", "scope")} for item in sheet]
    payload = {"guide": spec["guide"], "examples": examples, "criteria": criteria}
    weights = lambda reply: check_weights(reply.get("weights") if isinstance(reply, dict) else None, sheet)
    try:
        return weights(await call("WEIGHTS", payload))
    except ValueError as first:
        token = request_reserve.set(max(reserve, request_reserve.get()))
        try:
            reply = await call("WEIGHTS", {**payload, "response_format_error": str(first)})
        except BudgetExceeded:
            raise first from None
        finally:
            request_reserve.reset(token)
        return weights(reply)


def apply_weights(grade, weights):
    """Replace the grader's number with the weighted share of applicable criteria that were met.

    A criterion ruled not applicable leaves the denominator. One that could not be assessed is never
    counted as met: the score stays undetermined and its question is carried as a gap.
    """
    status = {row["id"]: row for row in grade["assessments"]}
    applicable = [key for key in weights if status[key]["status"] != "not_applicable"]
    grade["applicable"] = applicable
    if grade["score"] is None:
        return grade
    total = sum(weights[key] for key in applicable)
    for key in applicable:
        row = status[key]
        if row["status"] == "cannot_assess":
            field = "evidence_gaps" if row["cause"] == "evidence" else "rubric_gaps"
            if row["question"] not in [q.strip() for q in grade[field]]:
                grade[field].append(row["question"])
    if total <= 0 and not (grade["rubric_gaps"] or grade["evidence_gaps"]):
        grade["rubric_gaps"].append("No weighted criterion applies to this input.")
    if grade["rubric_gaps"] or grade["evidence_gaps"]:
        grade["score"] = None
        grade["readiness"] = "unscorable"
    else:
        grade["score"] = sum(weights[key] for key in applicable if status[key]["status"] == "met") / total
    return grade


def score_delta(before, after):
    # Weighted scores are float sums: an equal-weight trade, also against a score saved earlier, is a tie.
    return round(after - before, 9) + 0.0


def same_output(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def semantic_spec(spec):
    # The grader must not learn which diagnostic lenses ran or which facts R3 flagged.
    private = ("research_features", "required_facts", "required_facts_error", "reference_input_path",
               "evalgen_error", "evalgen_verifications", "frozen_diagnostic", "axis_review", "frozen_from",
               "pipeline_form", "weights")
    clean = {key: value for key, value in spec.items() if key not in private}
    if not spec.get("research_features", {}).get("evalgen"):
        return clean
    clean["requirements"] = [{key: value for key, value in row.items() if key != "code_check"}
                             for row in spec["requirements"]]
    if "scoring_sheet" in spec:
        clean["scoring_sheet"] = [
            {key: value for key, value in row.items()
             if key not in ("criterion_kind", "route", "code_check", "code_check_provenance")}
            for row in spec["scoring_sheet"]
        ]
    return clean


def _evalgen_observations(spec, grade, source, output):
    sources = {row["id"].strip(): row for row in spec["requirements"]}
    semantic = {row["id"]: row["status"] for row in grade.get("assessments", [])}
    results = []
    for item in spec["scoring_sheet"]:
        if item.get("route") != "executable":
            continue
        key = item["id"]
        check, provenance = _routed_check(spec, key, sources.get(key, {}))
        if check is None or check != item.get("code_check"):
            continue
        status, observation = observe(check, output, source)
        semantic_status = semantic.get(key)
        agreement = None if semantic_status is None or "cannot_assess" in (status, semantic_status) else status == semantic_status
        results.append({"id": key, "operator": check["operator"], "status": status, "provenance": provenance,
                        "observation": observation, "r9_status": semantic_status, "agreement": agreement})
    return results


def grading_evidence(run):
    """Project a runtime trace onto the task data the semantic judge may see."""
    if "trace" not in run:
        return None
    return [
        {"id": row["id"], "op": row["op"], "sources": row.get("source_order", list(row.get("inputs", {}))),
         "output": row["output"], **({"reused": True} if row.get("reused") else {})}
        for row in run["trace"]
        if "output" in row and "error" not in row and not row.get("skipped") and row.get("calls") != 0
        and not (row.get("each") and row["output"] == [])
        and not (row.get("reused") and row.get("when") and "skipped" not in row)
    ]


async def grade_output(call, spec, case, output, *, evidence=None):
    if spec["metric"] == "exact":
        equal = same_output(output, case["expected"])
        grade = {"score": int(equal), "reason": "exact match" if equal else "output differs",
                 "violations": [] if equal else ["exact mismatch"]}
        if spec.get("research_features", {}).get("evalgen") is True and "scoring_sheet" in spec:
            grade["evalgen"] = _evalgen_observations(spec, grade, case["input"], output)
        return grade
    validate_full_score_exception(spec)
    payload = {"spec": semantic_spec(spec), "input": case["input"],
               "expected": case.get("expected"), "output": output}
    if evidence is not None:
        payload["execution"] = evidence
    from .model import BudgetExceeded  # model imports this module, so the name is resolved at call time
    has_sheet = "scoring_sheet" in spec
    try:
        return _checked_grade(spec, case, output, await call("R9", payload), has_sheet)
    except ValueError as first:
        # One reply with a wrong or missing criterion ID must not cost the case its grade: ask once more,
        # naming what was wrong. A second invalid reply is reported as before.
        try:
            reply = await call("R9", {**payload, "response_format_error": str(first)})
        except BudgetExceeded:
            raise first from None
        return _checked_grade(spec, case, output, reply, has_sheet)


def _checked_grade(spec, case, output, reply, has_sheet):
    grade = reply
    if has_sheet and isinstance(reply, dict):
        # Legacy models may still emit a redundant list. Only validated sheet rows define it.
        grade = {"rubric_gaps": [], "evidence_gaps": [], **reply, "violations": []}
    try:
        check_grade(grade)
        if "readiness" not in grade:
            raise ValueError("R9 must give an explicit absolute readiness verdict")
        if has_sheet:
            grade["violations"] = _assessed_violations(grade, spec)
            if "weights" in spec:
                apply_weights(grade, spec["weights"])
    except ValueError as exc:
        if not has_sheet:
            raise
        raise GradeValidationError(str(exc), spec, reply, case.get("id")) from exc
    if has_sheet and spec.get("research_features", {}).get("evalgen") is True:
        grade["evalgen"] = _evalgen_observations(spec, grade, case["input"], output)
    return grade


def run_score(run):
    """A run's score, or None when it failed to execute or could not be graded."""
    if not run or run.get("execution_error") or "error" in run:
        return None
    return run.get("grade", {}).get("score")


def is_ready(run):
    return run_score(run) is not None and readiness(run["grade"]) == "ready"


def falls_short(run):
    """Failed to execute, or scored and not ready: a case more work on the pipeline could improve.
    An output the rubric cannot score is a question for the rubric and does not count."""
    return bool(run.get("execution_error")) or (run.get("grade", {}).get("score") is not None and not is_ready(run))


def readiness(grade):
    """Read the absolute disposition, including grades saved before it was explicit."""
    if not grade or grade.get("score") is None:
        return "unscorable"
    if "execution_failed" in grade.get("violations", []):
        return "invalid"
    if "readiness" in grade:
        if grade["readiness"] not in READINESS:
            raise ValueError("Unknown R9 readiness")
        return grade["readiness"]
    return "ready" if grade["score"] == 1 and not grade.get("violations") else "edit"


def repeat_status(first_grade, repeat_grade):
    """Free-text rationales and the order of violation IDs may differ on a repeat."""
    def fingerprint(grade):
        dispositions = frozenset((row["id"], row["status"], row.get("cause"), row.get("rule_id"))
                                 for row in grade.get("assessments", []))
        return (grade.get("score"), readiness(grade), frozenset(grade["violations"]), dispositions)

    return "stable" if fingerprint(first_grade) == fingerprint(repeat_grade) else "unstable"


async def verify_pair(call, spec, case, before, after):
    """Blindly judge both orders, then map A/B back to the same two actual outputs."""
    grades = [row.get("grade", {}) for row in (before, after)]
    if any("error" in row or "score" not in grade for row, grade in zip((before, after), grades)):
        return {"status": "error", "reason": "Both outputs need a completed grade under the same rubric."}
    if any(grade["score"] is None for grade in grades):
        questions = [q for grade in grades for field in ("rubric_gaps", "evidence_gaps")
                     for q in grade.get(field, [])]
        return {"status": "inconclusive", "reason": " | ".join(dict.fromkeys(questions))
                or "A single-output grade could not be determined."}
    if spec["metric"] == "exact":
        return {"status": "stable", "reason": "Exact comparison is deterministic."}
    if any("execution_error" in row for row in (before, after)):
        return {"status": "stable", "reason": "The execution failure was recorded by the runtime."}
    left, right = before["output"], after["output"]
    left_evidence, right_evidence = grading_evidence(before), grading_evidence(after)
    if same_output(left, right) and same_output(left_evidence, right_evidence):
        status = repeat_status(*grades)
        return {"status": status, "reason": "Compared the recorded grades of identical outputs."}

    async def judge(a, b, a_evidence, b_evidence, a_key, b_key):
        payload = {"mode": "pair", "spec": semantic_spec(spec), "input": case["input"],
                   "expected": case.get("expected"), "A": a, "B": b}
        if a_evidence is not None or b_evidence is not None:
            payload["execution"] = {"A": a_evidence, "B": b_evidence}
        from .model import BudgetExceeded  # model imports this module, so the name is resolved at call time

        async def verdict(request):
            reply = await call("R9", request)
            if (not isinstance(reply, dict) or reply.get("winner") not in ("A", "B", "tie", "indeterminate")
                    or any(reply.get(key) not in READINESS for key in ("A", "B"))
                    or not isinstance(reply.get("reason"), str) or not reply["reason"].strip()):
                raise ValueError("Invalid R9 pair verdict: winner must be A, B, tie or indeterminate, "
                                 f"A and B must each be one of {', '.join(READINESS)}, and reason must be text")
            return reply
        try:
            reply = await verdict(payload)
        except ValueError as first:
            # One malformed verdict must not withhold every candidate of the round: ask once more.
            try:
                reply = await verdict({**payload, "response_format_error": str(first)})
            except BudgetExceeded:
                raise first from None
        return {"winner": {"A": a_key, "B": b_key, "tie": "tie", "indeterminate": "indeterminate"}[reply["winner"]],
                a_key: reply["A"], b_key: reply["B"], "reason": reply["reason"]}

    forward, reverse = await asyncio.gather(
        judge(left, right, left_evidence, right_evidence, "before", "after"),
        judge(right, left, right_evidence, left_evidence, "after", "before"),
        return_exceptions=True)
    orders = {order: {"error": str(row)} if isinstance(row, Exception) else row
              for order, row in (("forward", forward), ("reverse", reverse))}
    if any("error" in row for row in orders.values()):
        return {"status": "error", "reason": "Could not complete both blind judgments.", "orders": orders}

    # Earlier judges could encode missing evidence as a tie with unscorable readiness.
    gaps = [f"{order}: {row['reason']}" for order, row in orders.items()
            if row["winner"] == "indeterminate" or "unscorable" in (row["before"], row["after"])]
    if gaps:
        return {"status": "inconclusive", "reason": " | ".join(gaps), "orders": orders}

    delta = score_delta(grades[0]["score"], grades[1]["score"])
    scored_winner = "after" if delta > 0 else "before" if delta < 0 else "tie"
    expected = dict(zip(("before", "after"), map(readiness, grades)))
    winner_flipped = forward["winner"] != reverse["winner"]
    readiness_flips = [key for key in expected if forward[key] != reverse[key]]
    # Only ready versus not ready decides selection and release. Edit and invalid both mean not ready, so a
    # judge that calls the discarded output "edit" where the single grade said "invalid" is not a conflict.
    readiness_conflicts = [key for key in expected
                           if any((row[key] == "ready") != (expected[key] == "ready") for row in orders.values())]
    supported = {scored_winner}
    if "weights" in spec and delta == 0 and not same_output(left, right):
        # A zero-weight requirement can still decide readiness at the same numeric score.
        old, new = (set(grade["violations"]) for grade in grades)
        readiness_gain = READINESS.index(expected["after"]) < READINESS.index(expected["before"])
        if new <= old and (readiness_gain or new < old):
            supported.add("after")
    score_conflict = any(row["winner"] not in supported for row in orders.values())
    unstable = winner_flipped or readiness_conflicts or score_conflict
    return {"status": "unstable" if unstable else "stable",
            "reason": "Blind judgments disagree with each other or with single-output grading."
                      if unstable else "Both blind orders agree with single-output grading.",
            "orders": orders, "winner_flipped": winner_flipped, "readiness_flips": readiness_flips,
            "score_conflict": score_conflict, "readiness_conflicts": readiness_conflicts}
