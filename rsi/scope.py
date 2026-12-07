"""Limit exploratory work after a localized rubric hold. Release stays on hold."""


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
