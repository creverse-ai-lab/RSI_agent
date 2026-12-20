"""The scoring sheet as an object of its own: carry it across runs, review its quality, measure each criterion.

Nothing here changes what the grader sees. A reviewed criterion stays as written until a person edits the guide,
because the sheet may only hold what the person's own sources establish.
"""

from .reliability import same_output
from .rubric import _contains_quote, human_sources

CHECKS = ("alignment", "boundary", "observable")
ACTIONS = {"refine": (1, 1), "split": (1, 1), "merge": (2, None)}
CARRIED = ("rubric_additions", "evalgen_verifications", "axis_review", "weights")


def _text(row, name):
    if not isinstance(row, dict) or not isinstance(row.get(name), str) or not row[name].strip():
        raise ValueError(f"AXIS_REVIEW requires nonempty text in {name}")
    return row[name].strip()


def frozen_criteria(record, guide, metric, design, validation=None):
    """The criteria of an earlier run, usable only for the guide, design cases, held-out validation cases and metric
    they were derived from."""
    source = record["checkpoint"].get("spec")
    if not isinstance(source, dict) or not isinstance(source.get("requirements"), list) \
            or not isinstance(source.get("preferences"), list):
        raise ValueError("spec_from run has no evaluation specification yet")
    if source.get("guide", "") != guide or source.get("metric") != metric:
        raise ValueError("spec_from run was specified for a different guide or metric")
    # Match the JSON values used by the run fingerprint. Python equality conflates True with 1.
    if not same_output(record["manifest"].get("design", []), design):
        raise ValueError("spec_from run derived its preferences from different design cases")
    if not same_output(record["manifest"].get("design_validation"), validation):
        # A required pattern means what its validation established: none, or these held-out cases.
        raise ValueError("spec_from run validated its preferences on different design_validation cases")
    frozen = {"requirements": source["requirements"], "preferences": source["preferences"],
              "rubric_version": source.get("rubric_version", 1)}
    frozen.update({key: source[key] for key in CARRIED if key in source})
    return frozen


def _criteria(spec):
    return [{key: item.get(key) for key in ("id", "kind", "question", "scoring_rule", "scope")}
            for item in spec["scoring_sheet"]]


async def review_axes(call, spec, design=()):
    """One advisory pass over the sheet. A malformed reply is reported, never applied in part."""
    criteria = _criteria(spec)
    known = [row["id"] for row in criteria]
    rules = {row["id"]: row["scoring_rule"] for row in criteria}
    sources = human_sources(spec["guide"], design)
    report = {"status": "clear", "rubric_version": spec.get("rubric_version", 1), "reviews": [], "suggestions": []}
    try:
        reply = await call("AXIS_REVIEW", {"sources": sources, "criteria": criteria})
        rows = reply.get("reviews") if isinstance(reply, dict) else None
        suggestions = reply.get("suggestions") if isinstance(reply, dict) else None
        if not isinstance(rows, list) or not isinstance(suggestions, list):
            raise ValueError("AXIS_REVIEW must return reviews and suggestions lists")
        seen = set()
        for row in rows:
            key = _text(row, "id")
            if key not in known or key in seen:
                raise ValueError(f"Unknown or duplicate reviewed criterion: {key}")
            seen.add(key)
            verdicts = {name: _text(row, name) for name in CHECKS}
            if set(verdicts.values()) - {"ok", "weak"}:
                raise ValueError("Each axis check is ok or weak")
            reason = _text(row, "reason")
            if rules[key] is None and verdicts["boundary"] == "ok":
                # An empty scoring rule leaves the boundary undefined; this needs no model judgment.
                verdicts["boundary"] = "weak"
                reason += " The scoring rule is empty, so met and violated are not defined."
            report["reviews"].append({"id": key, **verdicts, "reason": reason})
        if seen != set(known):
            raise ValueError("AXIS_REVIEW omitted a criterion")
        for row in suggestions:
            action, ids = _text(row, "action"), row.get("ids")
            if action not in ACTIONS:
                raise ValueError("Unknown axis suggestion action")
            low, high = ACTIONS[action]
            if (not isinstance(ids, list) or len(set(ids)) != len(ids) or set(ids) - set(known)
                    or len(ids) < low or (high is not None and len(ids) > high)):
                raise ValueError(f"Invalid criterion IDs for {action}")
            source, quote = row.get("source"), row.get("quote")
            cited = isinstance(quote, str) and bool(quote.strip())
            # A rewrite is only a candidate for the sheet when the person's own sources already say it.
            report["suggestions"].append({
                "action": action, "ids": ids, "reason": _text(row, "reason"), "proposal": _text(row, "proposal"),
                "grounded": cited and source in sources and _contains_quote(sources[source], quote),
                **({"source": source, "quote": quote} if cited else {})})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as error:
        return {**report, "status": "error", "reason": str(error), "reviews": [], "suggestions": []}
    weak = any(row[name] == "weak" for row in report["reviews"] for name in CHECKS)
    if weak or report["suggestions"]:
        report["status"] = "flagged"
    return report


def axis_scores(spec, runs):
    """How often each criterion was met across the given outputs. Empty without a scoring sheet."""
    rows = {item["id"]: {"id": item["id"], "kind": item["kind"], "met": 0, "unmet": 0,
                         "cannot_assess": 0, "not_applicable": 0}
            for item in spec.get("scoring_sheet", [])}
    for run in runs.values():
        for assessment in (run.get("grade") or {}).get("assessments") or []:
            row = rows.get(assessment.get("id"))
            if row is not None and assessment.get("status") in row:
                row[assessment["status"]] += 1
    for row in rows.values():
        judged = row["met"] + row["unmet"]
        row["pass_rate"] = row["met"] / judged if judged else None
    return list(rows.values())


def pick_focus(scores, setting):
    """The criterion a round attends to first: a named one, or the required one failed most often."""
    if not setting:
        return None
    if setting != "auto":
        if setting not in {row["id"] for row in scores}:
            raise ValueError(f"focus_axis is not a scoring sheet ID: {setting}")
        return setting
    failing = [row for row in scores if row["kind"] != "preference" and row["unmet"]]
    return max(failing, key=lambda row: row["unmet"])["id"] if failing else None


def fails_axis(run, axis):
    return any(row.get("id") == axis and row.get("status") == "unmet"
               for row in (run.get("grade") or {}).get("assessments") or [])


def axis_regressions(before, after):
    """Criteria failed by more outputs than before. Reported beside the mean, which can hide them."""
    prior = {row["id"]: row["unmet"] for row in before}
    return [row["id"] for row in after if row["unmet"] > prior.get(row["id"], 0)]
