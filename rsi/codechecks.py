"""Compile whitelisted guide predicates and observe them during shadow grading."""
from collections import Counter
import json
import re


_LITERAL_CLAUSE = re.compile(
    r'For every case, (?:the )?output (must equal|must contain|must not contain) (".*")\.',
    re.IGNORECASE,
)
_LITERAL_OPERATORS = {"must equal": "equals", "must contain": "contains", "must not contain": "excludes"}
_TRIM_CLAUSE = re.compile(
    r"(?:(?:사용자 )?입력의 (?:양쪽|앞뒤) 공백만 제거해 문자열로 반환한다\."
    r"\s*내부 공백과 대소문자는 (?:보존|유지)한다\."
    r"|Return the input text with only leading and trailing whitespace removed\.)",
    re.IGNORECASE,
)
_FIELD = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){0,7}"
_FIELD_NAME = rf"(?P<name>`{_FIELD}`|{_FIELD})"
_FIELD_CLAUSES = {
    "same_value": (
        rf"(?:Preserve|Keep) the input {_FIELD_NAME} field unchanged(?: in the output)?\.",
        rf"입력의 {_FIELD_NAME} 필드를 그대로(?: 출력에)? (?:보존|유지)한다\.",
        rf"(?:출력에서 )?입력의 {_FIELD_NAME} 필드는 (?:수정|변경)하지 않는다\.",
    ),
    "same_order": (
        rf"Preserve the order of elements in the input {_FIELD_NAME} field(?: in the output)?\.",
        rf"입력의 {_FIELD_NAME} 필드의 원소 순서를(?: 출력에)? (?:보존|유지)한다\.",
    ),
}
_SENTENCE_ENDS = ".!?。！？"
_MAX_LITERAL_LENGTH = 4096
_MISSING = object()


def _guide_contains_clause(guide, quote):
    return isinstance(guide, str) and re.search(
        rf"(?:^|[\r\n]|[{_SENTENCE_ENDS}]\s+)[ \t]*{re.escape(quote)}(?=\s|$)", guide
    ) is not None


def check_candidate(guide, requirement):
    """Validate schema and lexical evidence without deciding semantic entailment."""
    proposal = requirement.get("code_check")
    if (requirement.get("kind") != "rule" or not requirement.get("scoring_rule")
            or requirement.get("applies_when") != "" or requirement.get("exceptions") != []
            or requirement.get("uncertainty") != "" or not isinstance(proposal, dict)):
        return None
    operator, quote = proposal.get("operator"), proposal.get("quote")
    if (not isinstance(operator, str) or not isinstance(quote, str)
            or not quote.strip() or len(quote) > 6 * _MAX_LITERAL_LENGTH + 100
            or quote != requirement.get("evidence") or not isinstance(guide, str) or quote not in guide):
        return None
    if operator in _LITERAL_OPERATORS.values():
        literal = proposal.get("literal")
        if (proposal.keys() != {"operator", "literal", "quote"} or not isinstance(literal, str)
                or len(literal) > _MAX_LITERAL_LENGTH or (operator != "equals" and not literal)):
            return None
        encoded = {json.dumps(literal, ensure_ascii=ascii_only) for ascii_only in (True, False)}
        if not ((literal and literal in quote) or any(value in quote for value in encoded)):
            return None
    elif operator in ("same_trimmed_text", "same_value", "same_order"):
        if proposal.keys() != {"operator", "input_path", "output_path", "quote"}:
            return None
        for field in ("input_path", "output_path"):
            path = proposal[field]
            if (not isinstance(path, list) or len(path) > 8
                    or any(not isinstance(key, str) or len(key) > 128 or not key.strip() for key in path)):
                return None
            if not path and operator != "same_trimmed_text":
                return None
            if path and ".".join(path) not in quote:
                return None
    else:
        return None
    return dict(proposal)


def compile_check(guide, requirement):
    proposal = check_candidate(guide, requirement)
    if proposal is None:
        return None
    operator, quote = proposal["operator"], proposal["quote"]
    if quote != requirement.get("scoring_rule") or not _guide_contains_clause(guide, quote):
        return None
    if operator in _LITERAL_OPERATORS.values():
        clause = _LITERAL_CLAUSE.fullmatch(quote)
        if clause is None or _LITERAL_OPERATORS[clause[1].lower()] != operator:
            return None
        try:
            grounded_literal = json.loads(clause[2])
        except ValueError:
            return None
        if grounded_literal != proposal["literal"]:
            return None
    else:
        if operator == "same_trimmed_text":
            if _TRIM_CLAUSE.fullmatch(quote) is None:
                return None
            path = []
        else:
            clause = next((match for pattern in _FIELD_CLAUSES[operator]
                           if (match := re.fullmatch(pattern, quote, re.IGNORECASE))), None)
            if clause is None:
                return None
            path = clause["name"].strip("`").split(".")
        if proposal["input_path"] != path or proposal["output_path"] != path:
            return None
    return proposal


def _at_path(value, path):
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _compare_paths(check, source, output):
    operator = check["operator"]
    left = _at_path(source, check["input_path"])
    right = _at_path(output, check["output_path"])
    if operator == "same_trimmed_text":
        if isinstance(left, dict) and left.keys() == {"text"}:
            left = left["text"]
        if not isinstance(left, str) or not isinstance(right, str):
            return "cannot_assess", "Trimming requires a text input and output."
        if left.strip() == right:
            return "met", "The output matches the source with only outer whitespace removed."
        return "unmet", "The output differs from the source with outer whitespace removed."
    if left is _MISSING or right is _MISSING:
        return "cannot_assess", "The specified field is missing from the input or output."
    if operator == "same_order":
        if (not isinstance(left, list) or not isinstance(right, list)
                or any(isinstance(item, (dict, list)) for sequence in (left, right) for item in sequence)):
            return "cannot_assess", "Order requires comparable scalar lists in the specified field."
        source_items, output_items = ([json.dumps(item, allow_nan=False) for item in sequence]
                                      for sequence in (left, right))
        if Counter(source_items) != Counter(output_items):
            return "cannot_assess", "The output has different elements, so order cannot be isolated."
        if source_items == output_items:
            return "met", "The same elements remain in source order."
        return "unmet", "The same elements appear in a different order."
    if json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False):
        return "met", "The specified field equals its source value."
    return "unmet", "The specified field differs from its source value."


def observe(check, output, source=None):
    operator = check["operator"]
    if operator in ("same_trimmed_text", "same_value", "same_order"):
        return _compare_paths(check, source, output)
    if not isinstance(output, str):
        return "cannot_assess", "The literal check requires a text output."
    literal = check["literal"]
    if operator == "equals":
        lengths = f"Output length {len(output)}, guide literal length {len(literal)}."
        return ("met", f"Exact text match. {lengths}") if output == literal else (
            "unmet", f"Text differs from the guide literal. {lengths}")
    offset = output.find(literal)
    if offset < 0:
        status = "met" if operator == "excludes" else "unmet"
        return status, "The guide literal is absent from the output."
    status = "unmet" if operator == "excludes" else "met"
    return status, f"The guide literal starts at character offset {offset}."
