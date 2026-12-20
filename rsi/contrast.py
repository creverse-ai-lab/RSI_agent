"""What an accepted output does well and what separates it from a rejected one, one property at a time.

R2 reads whatever the design cases hold, so nothing switches this on or off. Every case has `expected`, the
answer a person accepted; a case may also carry `rejected`, outputs a person turned down for the same input.
R2 lists two kinds of atoms. A strength is one property an accepted output shows, also where a rejected output shows
it too. A difference is one property on which the two disagree. Atoms that repeat are grouped into preferences
that say which behaviour to move toward, which to move away from, and how the accepted outputs get there. The
code keeps an atom only when its quotations are in the outputs, and a direction only when such an atom supports it.

A preference is advisory: an output that misses it can still be ready. The code makes one required only when the
labelled outputs themselves confirm it. The analyst proposes: a pattern with verified differences from at least
MIN_REPEAT original cases is a candidate. Then every accepted and every rejected output is judged against the
candidates on its own, by the grader, without its label and without the analyst's evidence. A candidate becomes
required when no accepted output fails it and, in at least MIN_REPEAT original cases, the accepted output meets it
while a rejected output of the same case fails it. An accepted output that fails it is a counterexample. The
analyst never decides this, and a `required` it writes is discarded.

The design pairs that suggested a pattern also confirm it, so a coincidence they share (every accepted output starts
the same way) can pass. A manifest may add `design_validation`: labelled cases shaped like design cases that R2, the
pipeline and every later stage never see. A pattern that passed the design pairs stays required only when, judged
blind on these cases as well, no accepted output fails it or goes unjudged and it separates accepted from rejected
in at least MIN_REPEAT original validation cases, and no rejected output of these cases left it undecided. Anything
less, including a validation pass that could not finish, leaves it a preference. Only counts reach the record, never a
validation case. The judging of the design pairs, and of these cases, is optional: each pass starts only when the
requests left after what the run still needs (`reserve`) can grade every output, and stays within them. A caller
that learns what the run needs only later (a pipeline still to be designed) asks induce not to judge and calls confirm
once it knows; until then every pattern is only a preference.
"""
import asyncio
import json
import re

from .model import request_reserve
from .reliability import build_scoring_sheet, grade_output, same_output
from .rubric import _contains_quote, _json
from .trial import left

MAX_REJECTED = 5
MIN_REPEAT = 2  # original cases whose accepted/rejected pair must show the pattern before it is required
DIRECTION = ("toward", "away_from", "how")
SINGLE_PAIR = "Observed in one accepted/rejected pair only."
SINGLE_CASE = "Observed in one accepted output only."
NOT_SEPARATING = "A rejected output of the same case shows the same text, so this does not separate accepted from rejected."
NOT_VALIDATED = "Not confirmed on held-out validation examples, so it stays a preference."
NO_ROOM = "too few requests left to judge every {} output"


def _source(case, key):
    """The original item a case comes from, comparable whatever JSON value names it."""
    return json.dumps(case.get("source_id", key), sort_keys=True)


def _sources(cases):
    """One label per original item. Cases that share a source or an input, directly or through others, are one item."""
    root = {}

    def find(node):
        while root.setdefault(node, node) != node:
            node = root[node]
        return node

    for key, case in cases.items():
        for mark in (("source", _source(case, key)), ("input", json.dumps(case["input"], sort_keys=True))):
            root[find(mark)] = find(("case", key))
    return {key: find(("case", key)) for key in cases}


def check_validation(data):
    """Held-out labelled cases for semantic patterns. Shape, IDs and overlap are checked with the other splits."""
    if "design_validation" not in data:
        return
    if data.get("metric", "semantic") != "semantic":
        raise ValueError("design_validation belongs to a semantic evaluation")
    cases = data["design_validation"]
    if not isinstance(cases, list):
        raise ValueError("design_validation must list labelled cases")
    sources = {_source(case, case.get("id")) for case in cases if isinstance(case, dict) and case.get("rejected")}
    if len(sources) < MIN_REPEAT:
        raise ValueError(f"design_validation needs rejected outputs from at least {MIN_REPEAT} original cases")


def check_rejected(case, split):
    """A rejected output belongs to a design case, beside the answer the person accepted for the same input."""
    if "rejected" not in case:
        return
    rows = case["rejected"]
    if split != "design":
        raise ValueError("rejected outputs belong to design cases")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_REJECTED:
        raise ValueError(f"rejected must list 1 to {MAX_REJECTED} outputs")
    for row in rows:
        if not isinstance(row, dict) or "output" not in row or set(row) - {"output", "review"}:
            raise ValueError("each rejected row needs an output and may carry a review")
        if "review" in row and (not isinstance(row["review"], str) or not row["review"].strip()):
            raise ValueError("a rejected review must be nonempty text")
        if same_output(row["output"], case["expected"]):
            raise ValueError(f"design case {case['id']!r}: a rejected output equals the accepted one")


def _quoted(value, quote):
    # A quotation from structured output may be written as JSON with or without spaces, in sorted key order or in
    # the order R2 was shown.
    return (_contains_quote(value, quote) or quote in _json(value)
            or any(quote in json.dumps(value, ensure_ascii=False, sort_keys=order, separators=separators)
                   for order in (True, False) for separators in (None, (",", ":"))))


def _index(value):
    """A rejected_index written as an integral number in a string or a float is that integer; anything else is None."""
    if type(value) is float and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    return value if type(value) is int else None


def _ungrounded(row, pairs):
    """Why a difference cannot be used, or an empty string."""
    case = pairs.get(row.get("case_id"))
    if case is None:
        return "case_id names no design case with a rejected output"
    index = _index(row.get("rejected_index", 0))
    if index is None or not 0 <= index < len(case["rejected"]):
        return "rejected_index names no rejected output of that case"
    if not isinstance(row.get("property"), str) or not row["property"].strip():
        return "no property"
    sides = (("accepted_quote", case["expected"]), ("rejected_quote", case["rejected"][index]["output"]))
    # The prompt allows an empty quote, and null says the same.
    quotes = {name: "" if row.get(name) is None else row[name] for name, _ in sides}
    if any(not isinstance(quote, str) for quote in quotes.values()) or not any(quote.strip() for quote in quotes.values()):
        return "no quotation from either output"
    for name, value in sides:
        if quotes[name].strip() and not _quoted(value, quotes[name]):
            return f"{name} is not in that output"
    return ""


def _unshown(row, cases):
    """Why a strength cannot be used, or an empty string."""
    case = cases.get(row.get("case_id"))
    if case is None:
        return "case_id names no design case"
    if not isinstance(row.get("property"), str) or not row["property"].strip():
        return "no property"
    if not isinstance(row.get("quote"), str) or not row["quote"].strip():
        return "no quotation from the accepted output"
    return "" if _quoted(case["expected"], row["quote"]) else "quote is not in the accepted output"


def _atoms(found, why, shape):
    """The rows whose evidence holds, by ID, and the ones dropped with the reason."""
    kept, dropped = {}, []
    for row in found:
        key = row.get("id") if isinstance(row, dict) else None
        key = key.strip() if isinstance(key, str) else None
        if not key:
            dropped.append({"id": None, "reason": "no ID"})
        elif key in kept or any(key == gone["id"] for gone in dropped):
            # The first row keeps the ID; a second row under it cannot be cited unambiguously.
            dropped.append({"id": key, "reason": "duplicate ID"})
        elif not isinstance(row.get("case_id"), str):
            dropped.append({"id": key, "reason": "invalid case_id"})
        elif reason := why(row):
            dropped.append({"id": key, "reason": reason})
        else:
            kept[key] = {"id": key, **shape(row)}
    return kept, dropped


def _cited(row, name, kept):
    cited = row.pop(name, [])
    keys = cited if isinstance(cited, list) else []
    return bool(cited), list(dict.fromkeys(key.strip() for key in keys if isinstance(key, str) and key.strip() in kept))


async def induce(call, design, validation=None, *, reserve=None, judge=True):
    """Preferences for the scoring sheet and the record of the atoms that support them.

    `validation` holds the held-out labelled cases; only the blind grader sees them, one output at a time.
    `await reserve()` gives the requests the rest of the run still needs, asked before each judging pass.
    Without `judge` no output is graded and no pattern is required: a sheet that never grades the preferences
    has no use for it, and a caller may judge later with confirm.
    """
    cases = {case["id"]: case for case in design}
    pairs = {key: case for key, case in cases.items() if case.get("rejected")}
    reply = await call("R2", {"examples": design})
    # An analyst with no atom to list may leave either atom field out; the preferences are always required.
    lists = [reply.get(name, None if name == "preferences" else []) if isinstance(reply, dict) else None
             for name in ("differences", "strengths", "preferences")]
    if any(not isinstance(rows, list) for rows in lists):
        raise ValueError("R2 returned invalid lists")
    found, shown, rows = lists
    # A case ID padded with spaces names the case it names unpadded, as atom and preference IDs do.
    found, shown = ([{**row, "case_id": row["case_id"].strip()}
                     if isinstance(row, dict) and isinstance(row.get("case_id"), str) and row["case_id"] not in cases
                     and row["case_id"].strip() in cases else row for row in atoms] for atoms in (found, shown))
    text = lambda row, names: {name: row[name] for name in names if isinstance(row.get(name), str) and row[name].strip()}
    differences, dropped = _atoms(found, lambda row: _ungrounded(row, pairs), lambda row: {
        "case_id": row["case_id"], "rejected_index": _index(row.get("rejected_index", 0)), "property": row["property"].strip(),
        **text(row, ("accepted_quote", "rejected_quote", "accepted_observation", "rejected_observation"))})
    # A strength the rejected output shows too is a behaviour to keep, not a reason for the rejection.
    strengths, unshown = _atoms(shown, lambda row: _unshown(row, cases), lambda row: {
        "case_id": row["case_id"], "property": row["property"].strip(), **text(row, ("quote", "observation")),
        "also_in_rejected": any(_quoted(other["output"], row["quote"]) for other in cases[row["case_id"]].get("rejected", []))})
    # Two records of one original item are one observation, as for any other support.
    source = _sources(cases)
    preferences, unsupported = [], []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("R2 preferences must be objects")
        row = dict(row)
        # The code owns both promotion and evidence counts, even if the analyst asserts them in its reply.
        for field in ("required", "contrast_pairs", "strength_cases", "verified_pairs"):
            row.pop(field, None)
        if isinstance(row.get("id"), str):
            row["id"] = row["id"].strip()
        named_differences, contrasted = _cited(row, "difference_ids", differences)
        named_strengths, praised = _cited(row, "strength_ids", strengths)
        direction = {name: value.strip() for name in DIRECTION
                     if isinstance(value := row.pop(name, None), str) and value.strip()}
        notes = []
        if contrasted and {"toward", "away_from"} <= direction.keys():
            pair_cases = sorted({differences[key]["case_id"] for key in contrasted})
            row.update(direction, difference_ids=contrasted, contrast_pairs=len({source[key] for key in pair_cases}))
            if row["contrast_pairs"] == 1:
                notes.append(SINGLE_PAIR)
        elif praised and "toward" in direction:
            # Without a rejected counterpart there is a behaviour to keep, and nothing to move away from.
            pair_cases = []
            row.update({name: value for name, value in direction.items() if name != "away_from"})
            if all(strengths[key]["also_in_rejected"] for key in praised):
                notes.append(NOT_SEPARATING)
        else:
            pair_cases, praised = [], []
            if direction or named_differences or named_strengths:
                # A direction no verified atom supports is not passed on; the preference itself stays.
                unsupported.append(row.get("id"))
        if praised:
            good_cases = sorted({strengths[key]["case_id"] for key in praised})
            row.update(strength_ids=praised, strength_cases=len({source[key] for key in good_cases}))
            if "contrast_pairs" not in row and row["strength_cases"] == 1:
                notes.append(SINGLE_CASE)
            pair_cases = sorted({*pair_cases, *good_cases})
        if pair_cases:
            _, support = _cited(row, "support_ids", cases)
            row["support_ids"] = list(dict.fromkeys([*support, *pair_cases]))
        if notes:
            stated = row.get("uncertainty") if isinstance(row.get("uncertainty"), str) else ""
            row["uncertainty"] = " ".join(part for part in (stated.strip(), *notes) if part)
        preferences.append(row)
    record = {"status": "induced", "pairs": sum(len(case["rejected"]) for case in pairs.values()),
              "differences": list(differences.values()), "strengths": list(strengths.values()),
              "ungrounded": [*dropped, *unshown], "unsupported_directions": unsupported, "required": [], "verification": {}}
    if judge:
        await confirm(call, preferences, record, design, validation, reserve=reserve)
    return preferences, record


def candidates(preferences):
    """induce's preferences worth judging: verified differences in at least MIN_REPEAT original pairs, no counterexample.

    Only the code sets contrast_pairs, and only on a direction verified differences support.
    """
    return [row for row in preferences if row.get("contrast_pairs", 0) >= MIN_REPEAT and not row.get("counterexample_ids")]


async def confirm(call, preferences, record, design, validation=None, *, reserve=None):
    """Judge the candidate patterns of induce's preferences and mark the ones that pass as required, in place."""
    cases = {case["id"]: case for case in design}
    testing = candidates(preferences)
    verification = await _verify(call, testing, cases, _sources(cases), reserve) if testing else {}
    held_out = None if validation is None else await _validate(
        call, [row for row in testing if row.get("required")], validation, reserve, verification.get("reason"))
    record.update(required=[row["id"] for row in testing if row.get("required")], verification=verification,
                  **({"validation": held_out} if held_out is not None else {}))


async def _judge(call, candidates, cases):
    """Each accepted and rejected output graded alone against the candidates: statuses and unjudged outputs."""
    rows = [{"id": row["id"], "preference": row["preference"], "scope": row.get("scope", ""),
             "toward": row["toward"], "away_from": row["away_from"], "required": True} for row in candidates]
    spec = {"guide": "", "requirements": [], "preferences": rows, "metric": "semantic", "rubric_version": 1}
    spec["scoring_sheet"] = build_scoring_sheet(spec)
    outputs = [(key, None, case["expected"]) for key, case in cases.items()]
    outputs += [(key, index, other["output"]) for key, case in cases.items()
                for index, other in enumerate(case.get("rejected", []))]
    grades = await asyncio.gather(*(grade_output(call, spec, {"id": key, "input": cases[key]["input"]}, output)
                                    for key, _, output in outputs), return_exceptions=True)
    status, unjudged = {}, []
    for (key, index, _), grade in zip(outputs, grades):
        if isinstance(grade, BaseException) and not isinstance(grade, (ValueError, RuntimeError, OSError)):
            raise grade  # a defect of this program, not a judgment that failed
        if isinstance(grade, Exception):
            unjudged.append({"case_id": key, **({} if index is None else {"rejected_index": index}), "reason": str(grade)})
        else:
            status[key, index] = {row["id"]: row["status"] for row in grade["assessments"]}
    return status, unjudged


async def _judge_within(call, candidates, cases, reserve):
    """_judge for an optional pass, or None when the requests left after `reserve()` cannot grade every output.

    The reserve also holds during the pass, so a retried grade cannot spend it either.
    """
    need = await reserve() if reserve else 0
    free = left(call, reserve=need)
    if free is not None and free < sum(1 + len(case.get("rejected", [])) for case in cases.values()):
        return None
    token = request_reserve.set(max(need, request_reserve.get()))
    try:
        return await _judge(call, candidates, cases)
    finally:
        request_reserve.reset(token)


def _outcome(row, cases, source, status):
    """Accepted outputs that fail the pattern, those left unjudged, and the cases it separates."""
    seen = lambda key, index: status.get((key, index), {}).get(row["id"])
    failed = [key for key in cases if seen(key, None) == "unmet"]
    open_ = [key for key in cases if seen(key, None) not in ("met", "unmet", "not_applicable")]
    separated = sorted(key for key, case in cases.items() if seen(key, None) == "met"
                       and any(seen(key, index) == "unmet" for index in range(len(case.get("rejected", [])))))
    return failed, open_, separated, len({source[key] for key in separated})


async def _verify(call, candidates, cases, source, reserve):
    """Test the candidate patterns on the labelled outputs and mark the ones that pass as required.

    The judge sees one output, its input and the candidates as they would be graded: no label, no accepted answer
    beside a rejected one, and none of the analyst's quotations or case references.
    """
    judged = await _judge_within(call, candidates, cases, reserve)
    status, unjudged = judged or ({}, [])
    report = {"judged": len(status), "unjudged": unjudged, "patterns": []}
    if judged is None:
        report["reason"] = NO_ROOM.format("design")
    for row in candidates:
        failed, open_, separated, repeats = _outcome(row, cases, source, status)
        if judged is None:
            reason = report["reason"]
        elif failed:
            reason = "an accepted output does not meet it"
            row["counterexample_ids"] = list(dict.fromkeys(failed))
        elif open_:
            reason = "an accepted output could not be judged"
        elif repeats < MIN_REPEAT:
            reason = f"it separates accepted from rejected in {repeats} original case(s), fewer than {MIN_REPEAT}"
        else:
            reason = ""
            row.update(required=True, verified_pairs=repeats)
        report["patterns"].append({"id": row["id"], "required": not reason, "accepted_unmet": failed,
                                   "accepted_unjudged": open_, "separated_cases": separated,
                                   **({"reason": reason} if reason else {})})
    return report


async def _validate(call, qualified, validation, reserve, design_skipped=None):
    """Keep a design-qualified pattern required only when the held-out cases confirm it too.

    One blind grade per held-out output covers every qualified pattern, and nothing is spent when none qualified.
    The record holds counts and case-free reasons, never a held-out ID or text.
    """
    cases = {case["id"]: case for case in validation}
    source = _sources(cases)
    outputs = sum(1 + len(case.get("rejected", [])) for case in cases.values())
    report = {"cases": len(cases), "outputs": outputs,
              "sources_with_rejected": len({source[key] for key, case in cases.items() if case.get("rejected")})}
    if not qualified:
        return {**report, "status": "not_run", "reason": design_skipped or "no pattern passed the design pairs",
                "patterns": []}
    judged = await _judge_within(call, qualified, cases, reserve)
    status, unjudged = judged or ({}, [])
    reason = (NO_ROOM.format("validation") if judged is None else
              f"{len(unjudged)} validation output(s) could not be judged" if unjudged else "")
    report.update(status="incomplete" if reason else "validated", judged=len(status), unjudged=outputs - len(status), patterns=[])
    for row in qualified:
        failed, open_, _, repeats = _outcome(row, cases, source, status)
        # A rejected output the grader could not place leaves open whether the pattern separates it.
        doubtful = sum(status.get((key, index), {}).get(row["id"]) not in ("met", "unmet", "not_applicable")
                       for key, case in cases.items() for index in range(len(case.get("rejected", []))))
        why = reason or ("an accepted validation output does not meet it" if failed else
                         "an accepted validation output could not be judged" if open_ else
                         "a rejected validation output could not be judged" if doubtful else
                         f"it separates accepted from rejected in {repeats} original validation case(s), "
                         f"fewer than {MIN_REPEAT}" if repeats < MIN_REPEAT else "")
        if why:
            # Fail closed: the pattern stays a preference, with a reason that names no held-out case.
            row.pop("required", None)
            stated = row.get("uncertainty") if isinstance(row.get("uncertainty"), str) else ""
            row["uncertainty"] = " ".join(part for part in (stated.strip(), NOT_VALIDATED) if part)
        report["patterns"].append({"id": row["id"], "required": not why, "accepted_unmet": len(failed),
                                   "accepted_unjudged": len(open_), "rejected_unjudged": doubtful,
                                   "separated_sources": repeats,
                                   **({"reason": why} if why else {})})
    if reason:
        report["reason"] = reason
    return report


def directions(spec, fields=("id", "preference", "scope", *DIRECTION, "contrast_pairs", "strength_cases", "required")):
    """The preferences that say which way to move: what the accepted outputs do, how, and what the rejected ones do.

    A row without away_from was seen only in accepted outputs: a behaviour to keep, with nothing to move away from.
    """
    return [{name: row[name] for name in fields if row.get(name) not in (None, "")}
            for row in spec.get("preferences", []) if isinstance(row, dict) and row.get("toward")]
