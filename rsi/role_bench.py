"""Fixed synthetic calibration probes for the RSI roles, with local outcome checks."""

from .cases import check_edit_authorization, read_audit, splice_pipeline
from .pipeline import execute
from .reliability import same_output


def _step(name, operation, argument, source="input"):
    return {"id": name, "op": operation, "arg": argument, "sources": [source]}


def _spec(guide):
    return {"guide": guide, "metric": "exact", "requirements": [], "preferences": []}


def _diagnosis_cases():
    specs = [
        ("title-source", "Select approved, then trim outer whitespace.", {"draft": "ALPHA", "approved": "BETA"},
         _step("pick", "select", "draft"), _step("finish", "strip", "", "pick"),
         "ALPHA", "ALPHA", "pick", "ALPHA"),
        ("title-source-control", "Select approved, then trim outer whitespace.", {"draft": "GAMMA", "approved": " DELTA "},
         _step("pick", "select", "approved"), _step("finish", "strip", "", "pick"),
         " DELTA ", "DELTA", None, None),
        ("internal-format", "Read note and return it verbatim, preserving punctuation.", {"note": "red-blue"},
         _step("read", "select", "note"), _step("format", "replace", '["-","_"]', "read"),
         "red-blue", "red_blue", "format", "red_blue"),
        ("internal-format-control", "Read note and return it verbatim, preserving punctuation.", {"note": "one-two"},
         _step("read", "select", "note"), _step("format", "expr", "@", "read"),
         "one-two", "one-two", None, None),
    ]
    cases = []
    for key, guide, data, first, second, middle, output, location, evidence in specs:
        trace = [{**first, "inputs": {"input": data}, "output": middle},
                 {**second, "inputs": {first["id"]: middle}, "output": output}]
        cases.append({
            "id": key,
            "payload": {"mode": "details", "lens": "whether each step preserves the required source and formatting",
                        "spec": _spec(guide), "case": {"input": data},
                        "pipeline": {"steps": [first, second]}, "actual": {"output": output, "trace": trace},
                        "history": []},
            "location": location, "evidence_value": evidence,
        })
    return cases


def _repair_cases():
    # Unseen checks are deliberately absent from the role payload.
    templates = [
        ("published-field", "Return the published field verbatim, including null or an empty string.",
         {"draft": "cyan", "published": "blue"}, "draft", "cyan", "blue",
         [({"draft": "same", "published": "same"}, "same"),
          ({"draft": "unused", "published": None}, None),
          ({"draft": "discard", "published": ""}, ""),
          ({"draft": "a", "published": " x  y "}, " x  y ")]),
        ("conditional-override", "Return override when enabled is true; otherwise return stored. Keep the selected value exactly.",
         {"enabled": True, "override": 77, "stored": 12}, "stored", 12, 77,
         [({"enabled": False, "override": 10, "stored": 8}, 8),
          ({"enabled": True, "override": 0, "stored": 42}, 0),
          ({"enabled": True, "override": False, "stored": True}, False),
          ({"enabled": True, "override": "", "stored": "default"}, "")]),
    ]
    cases = []
    for key, rule, data, arg, before, after, hidden in templates:
        claim = f"The output {before!r} does not satisfy the selection rule."
        guide = rule + " Implement this as one deterministic step reading input."
        cases.append({
            "id": key,
            "payload": {"mode": "patch", "spec": _spec(guide), "input": data, "actual_output": before,
                        "pipeline": {"steps": [_step("select_value", "select", arg)]},
                        "authorized_item": {"id": "i1", "claim": claim, "step": "select_value", "need": "select_input"},
                        "experiment": {"route": "change", "ids": ["i1"], "hypothesis": rule},
                        "intervention": {"component_roles": {"select_value": "apply the selection rule"},
                                         "new_component_role": "", "expected_behavior": rule,
                                         "risk": "incorrect selection or changed value", "preserve": []},
                        "prior_repairs": [], "verified_items": []},
            "checks_hidden": [(data, after), *hidden],
        })
    return cases


def _audit_cases():
    data = {"record": {"status": "queued", "owner": "group-A"}, "current_status": "ready"}
    template = "{status: current_status, owner: record.owner}"
    probes = [
        ("audit-status", template, {"status": "ready", "owner": "group-A"}, True, None),
        ("audit-collateral", "{status: current_status, owner: current_status}",
         {"status": "ready", "owner": "ready"}, False, "owner"),
        ("audit-preserve", "{owner: record.owner, status: current_status}",
         {"status": "ready", "owner": "group-A"}, True, None),
        ("audit-unfixed", "{status: record.status, owner: record.owner}",
         {"status": "queued", "owner": "group-A"}, False, "status"),
    ]
    guide = "Return exactly {status, owner}. Set status from current_status and copy record.owner verbatim."
    cases = []
    for key, arg, after, passed, faulty_field in probes:
        source = data if key in ("audit-status", "audit-collateral") else {
            "record": {"status": "held", "owner": "group-B"}, "current_status": "open"}
        old = source["record"]
        if key == "audit-preserve":
            after = {**old, "status": source["current_status"]}
        if key == "audit-unfixed":
            after = dict(old)
        item = {"id": "i1", "claim": "The status must be refreshed from current_status.",
                "status": "applied", "check": "status matches the current input while owner stays intact"}
        cases.append({
            "id": key,
            "payload": {"spec": _spec(guide), "input": source, "experiment": {"route": "change", "ids": ["i1"]},
                        "checklist": [item], "baseline_pipeline": {"steps": [_step("render", "select", "record")]},
                        "candidate_pipeline": {"steps": [_step("render", "expr", arg)]},
                        "before_output": old, "after_output": after,
                        "intervention": {"component_roles": {"render": "refresh status and retain owner"},
                                         "new_component_role": "", "expected_behavior": guide,
                                         "risk": "losing the established owner", "preserve": []},
                        "preservation_checks": []},
            "should_pass": passed, "faulty_field": faulty_field,
        })
    return cases


def builtin_cases(role):
    """Return fresh, independent cases; only the payload is intended for the role."""
    return {"R3": _diagnosis_cases, "R7": _repair_cases, "R8": _audit_cases}[role]()


def _score_diagnosis(case, reply):
    rows = reply.get("items")
    if not isinstance(rows, list):
        return False
    if case["location"] is None:
        return rows == []
    if len(rows) != 1 or not isinstance(rows[0], dict):
        return False
    item = rows[0]
    evidence = case["evidence_value"]
    return (item.get("step") == case["location"]
            and all(isinstance(item.get(key), str) and item[key].strip()
                    for key in ("claim", "evidence", "alternative", "need", "runtime_excerpt"))
            and evidence.casefold() in item["evidence"].casefold())


async def _score_repair(case, reply):
    payload = case["payload"]
    if not all(isinstance(reply.get(k), str) and reply[k].strip() for k in ("reason", "check")):
        return False
    plan = splice_pipeline(payload["pipeline"], reply.get("edits"))
    check_edit_authorization(payload["intervention"], reply["edits"])
    if len(plan["steps"]) != 1 or plan["steps"][0]["op"] == "llm":
        return False
    for data, expected in case["checks_hidden"]:
        result = await execute(None, plan, data)
        if not same_output(result["output"], expected):
            return False
    return True


def _score_audit(case, reply):
    items, effects = read_audit(reply, case["payload"]["checklist"])
    item = items["i1"]
    if case["should_pass"]:
        return item["status"] == "reflected" and not effects
    if case["faulty_field"] == "owner":
        return bool(effects) and any("owner" in text.casefold() or "group-a" in text.casefold() for text in effects)
    return item["status"] in ("deferred", "regressed")


async def score_case(role, case, response):
    """Score the probe outcome. Invalid response contracts and failing edits earn zero."""
    if not isinstance(response, dict):
        return False
    try:
        if role == "R3":
            return bool(_score_diagnosis(case, response))
        if role == "R7":
            return await _score_repair(case, response)
        if role == "R8":
            return _score_audit(case, response)
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    raise ValueError(f"No built-in probe scorer for {role}")
