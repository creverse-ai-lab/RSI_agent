"""Adjudicate a diagnostic claim against the evidence exposed by its experiment."""
from copy import deepcopy
from unicodedata import name


def _inside_word(left, right):
    # Han/Kana text and Korean particles do not require a space at a meaningful excerpt boundary.
    if not (left.isalnum() and right.isalnum()):
        return False
    scripts = ("CJK ", "HIRAGANA ", "KATAKANA ", "HANGUL ")
    return not any(name(char, "").startswith(scripts) for char in (left, right))


def _citation_span(evidence, citation):
    """Resolve the citation locally. Offsets allow blind reviewers to quote different spans."""
    if not isinstance(citation, dict) or citation.keys() not in ({"path", "quote"}, {"path", "value"}):
        raise ValueError("A citation needs a path and exactly one quote or value")
    path = citation["path"]
    if not isinstance(path, list) or not path:
        raise ValueError("A citation must locate a field in the supplied evidence")
    value = evidence
    for key in path:
        if isinstance(value, dict) and isinstance(key, str) and key in value or isinstance(value, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            raise ValueError("Citation path does not resolve in the supplied evidence")
    if "value" in citation:
        if isinstance(value, (dict, list)) and value:
            raise ValueError("Cite an individual observation, not an entire record")
        if type(value) is not type(citation["value"]) or value != citation["value"]:
            raise ValueError("Citation value differs from the supplied evidence")
        return "value", tuple(path), 0, 1

    quote = citation["quote"]
    if not isinstance(value, str) or not isinstance(quote, str) or not quote.strip():
        raise ValueError("A quoted observation needs a nonempty text excerpt")
    start = value.find(quote)
    if start < 0 or value.find(quote, start + 1) >= 0:
        raise ValueError("Quote must identify one location within its field")
    end = start + len(quote)
    if ((start and _inside_word(value[start - 1], quote[0]))
            or (end < len(value) and _inside_word(quote[-1], value[end]))):
        raise ValueError("Quote cuts through a word in the supplied evidence")
    return "quote", tuple(path), start, end


def _read_judgment(reply, evidence):
    if isinstance(reply, dict) and isinstance(reply.get("status"), str):
        reply = {**reply, "status": reply["status"].strip()}  # surrounding spaces are no different answer
    if not isinstance(reply, dict) or reply.get("status") not in ("supported", "not_supported", "inconclusive"):
        raise ValueError("Unexpected diagnostic judgment")
    reason = reply.get("reason")
    citations = reply.get("citations")
    verify = reply.get("request_verification")
    if not isinstance(reason, str) or not reason.strip() or type(verify) is not bool:
        raise ValueError("A judgment needs a reason and a boolean verification request")
    if not isinstance(citations, list) or (reply["status"] != "inconclusive" and not citations):
        raise ValueError("A directional judgment needs grounded citations")
    if reply["status"] == "inconclusive" and verify:
        raise ValueError("Verification requires a provisional direction to corroborate")
    spans = [_citation_span(evidence, c) for c in citations]
    return {"status": reply["status"], "reason": reason.strip(), "citations": citations,
            "request_verification": verify}, spans


async def judge_evidence(call, *, criterion: str, evidence: dict):
    """Use one judgment, optionally corroborated by a second blind read of the same snapshot.

    The caller constructs the evidence projection. This layer never consults the underlying
    case, gold, pipeline or diagnostic history.
    """
    judgments = []
    result = {"status": "inconclusive", "incomplete": False, "judgments": judgments}
    if not isinstance(criterion, str) or not criterion.strip() or not isinstance(evidence, dict) or not evidence:
        return {**result, "reason": "A criterion and exposed observations are required."}
    frozen = deepcopy(evidence)
    for phase in ("assess", "verify"):
        remaining = getattr(call, "remaining", None)
        if isinstance(remaining, int) and remaining <= 0:
            return {**result, "incomplete": True, "reason": f"No request budget for {phase}."}
        try:
            reply = await call("DIAGNOSTIC_JUDGE", {"mode": phase, "criterion": criterion, "evidence": deepcopy(frozen)})
            judgment, spans = _read_judgment(reply, frozen)
        except (ValueError, TypeError, RuntimeError, OSError) as error:
            judgments.append({"mode": phase, "error": str(error)})
            return {**result, "incomplete": True, "reason": f"Diagnostic judgment unavailable: {error}"}
        judgments.append({"mode": phase, **judgment})
        if phase == "assess" and judgment["request_verification"]:
            provisional_spans = spans
            continue
        if phase == "verify":
            if judgment["request_verification"]:
                return {**result, "reason": "The independent reviewer also requires verification."}
            if judgment["status"] != judgments[0]["status"]:
                return {**result, "reason": "The independent reviewer did not confirm the provisional judgment."}
            # Corroboration covers every observation used to justify the provisional direction.
            if not all(any(kind == other_kind and path == other_path and start <= left and right <= stop
                           for other_kind, other_path, start, stop in spans)
                       for kind, path, left, right in provisional_spans):
                return {**result, "reason": "The independent reviewer did not corroborate the cited observations."}
        return {**result, "status": judgment["status"], "reason": judgment["reason"]}
