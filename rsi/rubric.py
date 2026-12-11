"""Audit semantic grading coverage using human sources and frozen development outputs."""
import hashlib
import json

from .model import BudgetExceeded
from .reliability import build_scoring_sheet, semantic_spec
from .scope import diagnostic_impact


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _view(dev, base_runs, candidate_runs, cases):
    # Never expose model proposals, experiment IDs, arm order, selection or scores.
    reports = {c["case_id"]: c for c in cases}
    rows = []
    for case in dev:
        key = case["id"]
        observations = {}
        for runs in (base_runs, *candidate_runs.values()):
            run = runs.get(key, {})
            if "output" not in run or "error" in run or "execution_error" in run:
                continue
            grade = run.get("grade", {})
            observation = {"output": run["output"], "grading": {
                name: grade[name] for name in ("reason", "violations", "rubric_gap", "rubric_gaps",
                                               "assessments", "evidence_gaps") if name in grade
            }}
            observations[_json(observation)] = observation
        row = {k: case[k] for k in ("id", "scope", "input", "expected", "review") if k in case}
        row["observations"] = [observations[k] for k in sorted(observations)]
        question = reports.get(key, {}).get("rubric_question")
        if question:
            row["rubric_question"] = question
        evaluator = reports.get(key, {}).get("evaluator_audit", {})
        if evaluator:
            row["grading_reasons"] = sorted({g["reason"] for g in (
                evaluator.get("baseline_grade"), evaluator.get("independent_grade")
            ) if isinstance(g, dict) and isinstance(g.get("reason"), str)})
        rows.append(row)
    return rows


def _contains_quote(value, quote):
    if isinstance(value, dict):
        return any(_contains_quote(v, quote) for v in value.values())
    if isinstance(value, list):
        return any(_contains_quote(v, quote) for v in value)
    if isinstance(value, str):
        return quote in value
    return value is not None and _json(value) == quote


def _text(obj, field):
    if not isinstance(obj, dict) or not isinstance(obj.get(field), str) or not obj[field].strip():
        raise ValueError(f"R10 requires nonempty text in {field}")
    return obj[field].strip()


def _list(obj, field):
    if not isinstance(obj, dict) or not isinstance(obj.get(field), list):
        raise ValueError(f"R10 requires an array in {field}")
    return obj[field]


def _case_ids(obj, known):
    ids = _list(obj, "case_ids")
    if not ids or any(not isinstance(i, str) or i not in known for i in ids):
        raise ValueError("R10 finding needs existing development case IDs")
    return sorted(set(ids))


def _scope_evidence(issue, spec):
    return {**{k: issue[k] for k in ("affected_scopes", "scope_reason") if k in issue},
            **diagnostic_impact(issue, spec)}


def _criterion_id(proposal):
    # The same test and scope get one ID even if different cases expose the gap.
    key = [" ".join(proposal[k].casefold().split()) for k in ("criterion", "scope", "check")]
    if proposal.get("clarifies_id"):
        key.append(proposal["clarifies_id"])
    return "RC-" + hashlib.sha256(_json(key).encode()).hexdigest()[:16]


async def _source_checks(call, sources, proposed, report):
    plan = await call("R10", {"mode": "plan_source_checks",
                              "proposals": [{k: p[k] for k in ("id", "criterion", "scope", "check")}
                                            for p in proposed.values()]})
    questions = {}
    for row in _list(plan, "questions"):
        key = _text(row, "id")
        if key not in proposed or key in questions:
            raise ValueError("Invalid or duplicate R10 source-check question ID")
        questions[key] = _text(row, "question")
    if questions.keys() != proposed.keys():
        raise ValueError("R10 source-check plan omitted a proposed criterion")

    checks = {}
    for key, question in questions.items():
        raw = await call("R10", {"mode": "answer_source_check", "question": question, "sources": sources})
        status = _text(raw, "status")
        if status not in {"grounded", "insufficient"}:
            raise ValueError("Invalid R10 source-check answer status")
        check = {"id": key, "question": question, "answer": _text(raw, "answer"), "status": status}
        if status == "grounded":
            citations = [{k: _text(citation, k) for k in ("source", "quote")}
                         for citation in _list(raw, "citations")]
            if citations and all(c["source"] in sources and _contains_quote(sources[c["source"]], c["quote"])
                                 for c in citations):
                check["citations"] = citations
            else:
                check["status"] = "insufficient"
                check["grounding_error"] = "독립 답변의 인용을 사용자 출처에서 확인할 수 없음"
        report["source_checks"].append(check)
        checks[key] = check
    return checks


def human_sources(guide, design):
    """What the person supplied: the guide and the answers and reviews of the design cases."""
    sources = {"guide": guide}
    for sample in design:
        sources["design:" + sample["id"]] = {k: sample[k] for k in ("expected", "review") if k in sample}
    return sources


async def audit(call, spec, design, dev, base_runs, candidate_runs, cases):
    """Return the unchanged or amended spec and an auditable, all-or-nothing decision."""
    version = spec.get("rubric_version", 1)
    report = {"status": "exact", "reason": "", "version_before": version, "version_after": version,
              "proposals": [], "unresolved": [], "verdicts": [], "added_ids": []}
    if spec["metric"] == "exact":
        report["reason"] = "정확 일치 지표는 코드가 고정된 참조와 대조한다."
        return spec, report

    sources = human_sources(spec["guide"], design)
    known = {c["id"] for c in dev}
    existing = {a["id"] for a in spec.get("rubric_additions", [])}
    try:
        rows = _view(dev, base_runs, candidate_runs, cases)
        # Attribute unresolved criteria before comparing them to experiment dependencies locally.
        payload = {"spec": semantic_spec(spec), "sources": sources, "development": rows}
        data = await call("R10", {"mode": "audit", **payload})
        report["reason"] = _text(data, "reason")
        for issue in _list(data, "unresolved"):
            finding = {"question": _text(issue, "question"), "case_ids": _case_ids(issue, known),
                       **_scope_evidence(issue, spec)}
            quote = issue.get("precedence_quote")
            if isinstance(quote, str) and quote.strip() and quote in sources["guide"]:
                finding["precedence_quote"] = quote
            report["unresolved"].append(finding)
        proposed = {}
        for row in _list(data, "proposals"):
            p = {k: _text(row, k) for k in ("criterion", "check", "scope", "source", "quote")}
            if row.get("clarifies_id") is not None:
                target = _text(row, "clarifies_id")
                if not any(item["id"] == target and item["scoring_rule"] is None
                           for item in spec.get("scoring_sheet", [])):
                    raise ValueError("R10 proposed a clarification for an unknown or settled criterion")
                p["clarifies_id"] = target
            p.update(id=_criterion_id(p), case_ids=_case_ids(row, known))
            report["proposals"].append(p)
            if p["source"] not in sources or not _contains_quote(sources[p["source"]], p["quote"]):
                report["unresolved"].append({"question": "사용자 출처에서 해당 인용문을 확인할 수 없음",
                                             "criterion_id": p["id"], "case_ids": p["case_ids"]})
            elif p["id"] in existing:
                report["verdicts"].append({"id": p["id"], "status": "duplicate", "reason": "이미 적용한 기준"})
            elif p["id"] not in proposed:
                proposed[p["id"]] = p
        if proposed and not report["unresolved"]:
            # Independent verification sees the original evidence and scope, not the auditor's conclusion.
            payload = {**payload, "mode": "verify", "proposals": list(proposed.values())}
            checks = {}
            if spec.get("research_features", {}).get("cove", False):
                report["source_checks"] = []
                checks = await _source_checks(call, sources, proposed, report)
                payload["source_checks"] = report["source_checks"]
            response = await call("R10", payload)
            checked = set()
            for raw in _list(response, "verdicts"):
                key, status = _text(raw, "id"), _text(raw, "status")
                if key not in proposed or key in checked or status not in {"supported", "duplicate", "unresolved"}:
                    raise ValueError("Invalid or duplicate R10 verification verdict")
                checked.add(key)
                verdict = {"id": key, "status": status, "reason": _text(raw, "reason")}
                scope_evidence = _scope_evidence(raw, spec)
                if status == "supported" and key in checks and checks[key]["status"] == "insufficient":
                    status = "unresolved"
                    verdict.update(status=status, reason="독립 출처 답변의 근거 부족으로 제안 기준을 확정할 수 없음")
                    scope_evidence = {}
                report["verdicts"].append(verdict)
                if status == "unresolved":
                    report["unresolved"].append({"question": verdict["reason"], "criterion_id": key,
                                                 "case_ids": proposed[key]["case_ids"], **scope_evidence})
            if checked != set(proposed):
                raise ValueError("R10 verification omitted a proposed criterion")
        if report["unresolved"]:
            for issue in report["unresolved"]:
                if "criterion_impact" not in issue:
                    issue.update(diagnostic_impact({}, spec))
            report.update(status="unresolved", reason="기존 입력으로 기준을 확정할 수 없어 명세 갱신을 보류했다.")
            return spec, report
        accepted = [proposed[v["id"]] for v in report["verdicts"] if v["status"] == "supported"]
        if not accepted:
            report["status"] = "unchanged"
            return spec, report
        # Keep development cases, example answers and gold quotes out of the scoring rubric.
        # The provenance remains in the audit report. R9 needs only the authored test and scope.
        additions = [{k: p[k] for k in ("id", "criterion", "check", "scope", "source", "clarifies_id") if k in p}
                     for p in accepted]
        revised = {**spec, "rubric_version": version + 1,
                   "rubric_additions": [*spec.get("rubric_additions", []), *additions]}
        if "scoring_sheet" in spec:
            revised["scoring_sheet"] = build_scoring_sheet(revised)
        report.update(status="revised", version_after=version + 1, added_ids=[p["id"] for p in additions])
        return revised, report
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        report.update(status="budget_exhausted" if isinstance(error, BudgetExceeded) else "error",
                      reason=f"R10 감사 미완료: {error}")
        return spec, report
