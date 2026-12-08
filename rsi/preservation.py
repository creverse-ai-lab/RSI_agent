"""Track the origin of frozen output values and validate trial-local releases."""
from copy import deepcopy


def merge_preservation(*groups):
    """Keep every distinct constraint from the reviewed plan and the narrower route."""
    rules = []
    for group in groups:
        if not isinstance(group, list):
            raise ValueError("preserve must be a list of output invariants")
        for rule in group:
            _validate_rule(rule)
            if rule not in rules:
                rules.append(deepcopy(rule))
    return rules


def _validate_rule(rule):
    if not isinstance(rule, dict) or set(rule) - {
            "path", "ignore_literals", "reason", "until_item", "source", "source_evidence"}:
        raise ValueError("Unknown output preservation rule")
    _paths([rule.get("path")])
    for field in ("reason", "until_item", "source_evidence"):
        if field != "reason" and field not in rule:
            continue
        if not isinstance(rule.get(field), str) or not rule[field].strip():
            raise ValueError(f"preserve.{field} must be nonempty text")
    literals = rule.get("ignore_literals", [])
    if not isinstance(literals, list) or any(not isinstance(t, str) or not t.strip() for t in literals):
        raise ValueError("Invalid preserve.ignore_literals")
    source = rule.get("source", "unspecified")
    if source not in ("experiment", "user_guide", "verified_repair", "unspecified"):
        raise ValueError("Unknown preservation source")
    if source != "unspecified" and "source_evidence" not in rule:
        raise ValueError("Attributed preservation rules require source_evidence")


def _paths(values):
    if not isinstance(values, list):
        raise ValueError("Preservation releases must list exact JSON paths")
    paths = set()
    for path in values:
        if not isinstance(path, list) or any(not (isinstance(k, str) or type(k) is int and k >= 0) for k in path):
            raise ValueError("Invalid preservation release path")
        value = tuple(path)
        if value in paths:
            raise ValueError("Duplicate preservation release path")
        paths.add(value)
    return paths


def _overlap(a, b):
    length = min(len(a), len(b))
    return a[:length] == b[:length]


def reviewed_preservation(rules, release_paths, scope_review, item_id, prior_rules=()):
    """Return trial-local rules; only an independently reviewed, owned experiment can be relaxed."""
    requested = _paths(release_paths)
    if not requested:
        return deepcopy(rules)
    if (not isinstance(scope_review, dict) or scope_review.get("id") != item_id
            or scope_review.get("status") != "aligned" or not isinstance(scope_review.get("reason"), str)
            or not scope_review["reason"].strip() or _paths(scope_review.get("released_paths")) != requested):
        raise ValueError("Independent review must approve each preservation release")
    allowed = set()
    protected = [tuple(rule["path"]) for rule in prior_rules]
    for rule in rules:
        path = tuple(rule["path"])
        if (rule.get("source") == "experiment" and rule.get("owner_item") == item_id
                and rule.get("source_evidence") and "until_item" not in rule and "frozen_value" in rule):
            allowed.add(path)
        else:
            protected.append(path)
    if not requested <= allowed:
        raise ValueError("Only the active item's explicitly frozen experimental paths may be released")
    if any(_overlap(path, fixed) for path in requested for fixed in protected):
        raise ValueError("A release overlaps an invariant or a previously verified item")
    return [deepcopy(rule) for rule in rules if tuple(rule["path"]) not in requested]
