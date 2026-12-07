"""Limit exploratory work after a localized rubric hold. Release stays on hold."""


def diagnostic_impact(issue, spec):
    """Return a conservative dependency record for a project-defined diagnostic."""
    probe = spec.get("frozen_diagnostic")
    if not probe:
        return {}
    criteria = spec["diagnostic_criteria"]
    affected = issue.get("affected_criteria")
    sources = issue.get("criterion_sources")
    reason = issue.get("criterion_reason")
    if (not isinstance(affected, list) or not affected
            or any(not isinstance(key, str) or key not in criteria for key in affected)
            or not isinstance(sources, dict) or set(sources) != set(affected)
            or any(sources[key] != criteria[key] or criteria[key] not in spec["guide"] for key in affected)
            or not isinstance(reason, str) or not reason.strip()):
        return {"criterion_impact": "unknown", "dependent_experiments": [probe["id"]]}
    return {"criterion_impact": "grounded", "affected_criteria": sorted(set(affected)),
            "criterion_sources": sources, "criterion_reason": reason,
            "dependent_experiments": [probe["id"]] if set(affected).intersection(probe["depends_on"]) else []}


def independent_frozen_diagnostic(report, ungraded):
    """Every policy gap, including gaps that prevented scoring an output, needs an attribution."""
    issues = report.get("unresolved")
    if (report["status"] != "unresolved" or not issues or report.get("rescore_errors")
            or any(i.get("criterion_impact") != "grounded" or i.get("dependent_experiments") != [] for i in issues)):
        return False
    covered = {(key, " ".join(i["question"].split())) for i in issues for key in i["case_ids"]}
    return all(not row["evidence_gaps"] and row["questions"]
               and all((row["case_id"], " ".join(q.split())) in covered for q in row["questions"])
               for row in ungraded)


def scoped_hold(report, dev):
    """Return blocked scopes only when each unresolved question has an explicit impact boundary.

    An empty result means the caller cannot safely isolate the hold.
    """
    if (report.get("status") != "unresolved" or not isinstance(report.get("unresolved"), list)
            or not report["unresolved"]
            or report.get("ungraded") or report.get("rescore_errors")):
        return []
    by_id = {case["id"]: case.get("scope") for case in dev}
    if not by_id or any(not isinstance(scope, str) or not scope.strip() for scope in by_id.values()):
        return []
    known = set(by_id.values())
    blocked = set()
    for issue in report["unresolved"]:
        if not isinstance(issue, dict):
            return []
        affected = issue.get("affected_scopes")
        reason = issue.get("scope_reason")
        case_ids = issue.get("case_ids")
        if (not isinstance(reason, str) or not reason.strip()
                or not isinstance(affected, list) or not affected
                or any(not isinstance(scope, str) or scope not in known for scope in affected)
                or not isinstance(case_ids, list) or not case_ids
                or any(not isinstance(key, str) or key not in by_id or by_id[key] not in affected for key in case_ids)):
            return []
        blocked.update(affected)
    return sorted(blocked) if blocked != known else []
