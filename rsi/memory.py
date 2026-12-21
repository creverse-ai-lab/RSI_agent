"""Experience carried between runs. Off unless the project asks for it.

The optimizer repairs one pipeline per run and needs nothing from other runs to do so. With
`memory: true` a run also reads what earlier runs of the same project tried; `{"scope": "all"}` extends
that to every project in the database. Each lesson records the kind of problem, the mechanism that was changed and why, what was predicted,
and what was measured: the local audit and the cross-case comparison. It stores no case fields, only `sources`:
short keys of every design and development input the writing run saw, as written and with spacing and letter case
folded. A run withholds a lesson whose sources include one of its own held-out inputs, so a lesson from a run that saw
a case held out here never reaches it, paraphrased or not. The roles' free text may also quote a case: a lesson quoting a held-out
value of the reading run, whole or in part, is withheld. A paraphrase of a held-out case whose input differs from every
case the writing run saw by more than spacing and letter case is not caught. A later run reads lessons from other runs
as a prior on which mechanism to try; the current case's own verification still decides what may be edited.
Opt-in repair reuse also retains structural arguments from eligible deterministic repairs.
"""
import hashlib
import json
import re

from .fewshot import held_out
from .replanning import repair_step_id
from .pipeline import _expression, step_shape

TEXT_LIMIT = 300
RECALL_WINDOW = 200
# A held-out value shorter than this (after folding case and spaces) names no particular case and is not matched.
MIN_HELD_TEXT = 4
# A lesson sharing a contiguous piece this long with a held-out string quotes it, also when the quote was cut. On the
# repository's examples and benchmarks no lesson quoting another case of the same task shares more than 14 characters.
MIN_SHARED_TEXT = 20


def memory_config(manifest):
    """Absent or false: neither read nor write lessons. `scope` is "project" (default) or "all"."""
    raw = manifest.get("memory", False)
    if raw is False:
        return None
    if raw is True:
        raw = {}
    limit = raw.get("limit", 6) if isinstance(raw, dict) else None
    if (not isinstance(raw, dict) or set(raw) - {"limit", "scope", "reuse_repairs"}
            or type(raw.get("reuse_repairs", False)) is not bool or type(limit) is not int or not 1 <= limit <= 20
            or raw.get("scope", "project") not in ("project", "all")):
        raise ValueError('memory must be a boolean or an object with limit (1..20), scope ("project" or "all"),'
                         ' and reuse_repairs (boolean)')
    return {"limit": limit, "scope": raw.get("scope", "project"),
            **({"reuse_repairs": True} if raw.get("reuse_repairs") else {})}


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value) is not None


def _structural_expr(arg):
    if not isinstance(arg, str):
        return False
    try:
        nodes = [_expression(arg).parsed]
    except ValueError:
        return False
    while nodes:
        node = nodes.pop()
        kind = node["type"]
        if kind in {"field", "key_val_pair"}:
            if not _identifier(node["value"]):
                return False
        elif kind == "index":
            if type(node["value"]) is not int:
                return False
        elif kind not in {"identity", "current", "subexpression", "index_expression", "projection",
                          "value_projection", "flatten", "multi_select_dict", "multi_select_list", "pipe"}:
            return False
        nodes.extend(node["children"])
    return True


def _safe_repair(before, after):
    if not isinstance(after, dict) or set(after) != {"id", "op", "arg", "sources"}:
        return False
    if not isinstance(before, dict) or before == after or before != {**after, "arg": before.get("arg")}:
        return False
    op = after["op"]
    if op == "select":
        return _identifier(before["arg"]) and _identifier(after["arg"])
    return op == "expr" and _structural_expr(before["arg"]) and _structural_expr(after["arg"])


def repair_template(edits, item, scope, contract):
    """Keep only the structural arguments of one verified, authorized argument change."""
    if not isinstance(edits, list) or len(edits) != 1:
        return None
    edit, = edits
    before, after = edit["before"], edit["after"]
    if not _safe_repair(before, after) or not item.get("need") or item["need"] == "unknown":
        return None
    if before["id"] != repair_step_id(item) or before["id"] not in contract.get("component_roles", {}):
        return None
    return {"version": 1, "scope": scope, "op": after["op"], "before_arg": before["arg"], "after_arg": after["arg"]}


def reused_proposal(experience, plan, item, case, contract):
    target = next(((index, step) for index, step in enumerate(plan["steps"]) if step["id"] == repair_step_id(item)), None)
    if target is None:
        return None
    index, before = target
    matches = []
    for lesson in experience:
        template = lesson.get("repair_template")
        if (not isinstance(template, dict) or lesson.get("need") != item.get("need")
                or template.get("before_arg") != before["arg"] or template.get("op") != before["op"]
                or lesson.get("local_outcome") != "verified"
                or lesson.get("cross_case") not in ("selected", "eligible_not_selected")):
            continue
        after = {**before, "arg": template.get("after_arg")}
        edits = [{"index": index, "before": before, "after": after}]
        if repair_template(edits, item, case.get("scope"), contract) == template and edits not in matches:
            matches.append(edits)
    if len(matches) == 1:
        return {"edits": matches[0], "check": contract["expected_behavior"],
                "reason": "A verified repair matched this step, finding and authorization."}
    return None


def _clip(text):
    if not isinstance(text, str) or not text.strip():
        return None
    text = " ".join(text.split())
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT - 1] + "…"


def mechanism(edits):
    """Describe step edits by operation and wiring only, with no project text."""
    rows = []
    for edit in edits or []:
        before, after = edit.get("before"), edit.get("after")
        if before is None and isinstance(after, dict):
            rows.append(f"append {step_shape(after)}")
        elif after is None and isinstance(before, dict):
            rows.append(f"remove {step_shape(before)}")
        elif isinstance(before, dict) and isinstance(after, dict):
            if before["op"] != after["op"]:
                text = f"replace {step_shape(before)} with {step_shape(after)}"
            else:
                text = f"edit {after['op']} {'instruction' if after['op'] == 'llm' else 'argument'}"
            if before.get("sources") != after.get("sources"):
                text += " and rewire its sources"
            rows.append(text)
    return rows


def structure(before, after):
    def outline(plan):
        return " > ".join(step_shape(step) for step in plan["steps"])
    return [f"from {outline(before)}", f"to {outline(after)}"]


def _cross_case(rd, candidate_id, withheld):
    arm = rd["candidates"].get(candidate_id)
    if arm is None:
        return "not_compared"
    if withheld:
        return "withheld"
    if rd.get("selected") == candidate_id:
        return "selected"
    comparison = arm["comparison"]
    if comparison.get("eligible"):
        return "eligible_not_selected"
    pairs = comparison.get("pairs", {}).values()
    if any(p.get("delta", 0) < 0 or p.get("new_violations") or p.get("readiness_regressed") for p in pairs):
        return "regressed_another_case"
    return "no_measured_gain"


def lessons_from_round(rd, project, metric, parent, *, repair_scopes=None):
    """Turn one finished round into lessons. `parent` is the pipeline the round started from."""
    base = {"project": project, "metric": metric, "round": rd["round"]}
    withheld = rd.get("selected") is None
    lessons = []
    for case in rd["cases"]:
        case_id = case.get("case_id")
        items = {item["id"]: item for item in case.get("items", [])}
        candidate_id = (case.get("repair_origin") or {}).get("candidate_id")
        for step in case.get("repair_steps", []):
            item = items.get(step["id"], {})
            proposal = item.get("proposal") if isinstance(item.get("proposal"), dict) else {}
            plan = item.get("repair_plan") or {}
            if step["outcome"] == "unattempted":
                continue
            lesson = {**base, "kind": "item_repair", "need": item.get("need"), "problem": _clip(item.get("claim")),
                            "mechanism": mechanism(proposal.get("edits")), "action": _clip(plan.get("action")),
                            "rationale": _clip(proposal.get("reason")),
                            "predicted": _clip(proposal.get("check") or plan.get("expected_behavior")),
                            "local_outcome": step["outcome"], "local_reason": _clip(step.get("reason")),
                            "cross_case": _cross_case(rd, candidate_id, withheld) if step["outcome"] == "verified"
                                          else "not_compared"}
            if repair_scopes is not None and case_id in repair_scopes and step["outcome"] == "verified":
                contract = case.get("intervention", {})
                contract = contract.get("per_item", {}).get(step["id"], contract)
                if lesson["cross_case"] in ("selected", "eligible_not_selected") and (template := repair_template(
                        proposal.get("edits"), item, repair_scopes[case_id], contract)):
                    lesson["repair_template"] = template
            lessons.append(lesson)
    report = rd.get("redesign") or {}
    for trial in report.get("trials", []):
        outcome = trial["outcome"]
        lessons.append({**base, "kind": "redesign", "need": None, "problem": f"redesign after {report.get('trigger')}",
                        "mechanism": structure(parent, trial["pipeline"]), "action": _clip("; ".join(trial["changes"])),
                        "rationale": _clip(trial.get("reason")), "predicted": _clip(trial["check"]),
                        "local_outcome": outcome,
                        "cross_case": outcome if outcome.startswith("eliminated") or outcome == "already_compared"
                                      else _cross_case(rd, trial["pipeline_id"], withheld)})
    shown = rd.get("few_shot") or {}
    if shown.get("status") == "compared":
        lessons.append({**base, "kind": "few_shot", "need": None, "problem": "no selectable repair for a model step",
                        "mechanism": [f"examples on {count} model step(s)" for count in [len(shown["steps"])]],
                        "action": f"origins {shown['origins']}", "rationale": None, "predicted": None,
                        "local_outcome": shown["outcome"],
                        "cross_case": _cross_case(rd, shown["pipeline_id"], withheld)})
    return lessons


def select_lessons(lessons, needs, limit, *, kinds=("item_repair", "redesign", "few_shot")):
    """Prefer the same problem type, keep both what held and what failed, and drop repeats."""
    needs = {need for need in needs if need}
    seen, ranked = set(), []
    for position, lesson in enumerate(lessons):
        if lesson["kind"] not in kinds:
            continue
        key = (lesson["kind"], lesson.get("need"), tuple(lesson["mechanism"]), lesson["local_outcome"], lesson["cross_case"])
        if key in seen:
            continue
        seen.add(key)
        measured = lesson["cross_case"] not in ("not_compared", "withheld")
        ranked.append(((lesson.get("need") not in needs, not measured, position),
                       {key: value for key, value in lesson.items() if key != "repair_template"}))
    ranked.sort(key=lambda row: row[0])
    return [lesson for _, lesson in ranked[:limit]]


def _fold(text):
    return " ".join(text.split()).casefold()


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def case_key(value, *, exact=False):
    """A short stable key of a case input: `=` and the input as written, or `~` and the input with its string values
    folded, which an edit of spacing or letter case keeps."""
    def folded(item):
        if isinstance(item, str):
            return _fold(item)
        if isinstance(item, dict):
            return {key: folded(child) for key, child in item.items()}
        return [folded(child) for child in item] if isinstance(item, list) else item
    text = json.dumps(value if exact else folded(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return ("=" if exact else "~") + hashlib.sha256(text.encode()).hexdigest()[:16]


def _keys(cases, *, exact):
    return {case_key(case["input"], exact=exact) for case in cases if isinstance(case, dict) and "input" in case}


def _seen(manifest):
    """The cases a run of this manifest could see. One manifest never shares an input between splits, so read again it
    keeps its own lessons."""
    return [case for split in ("design", "dev") for case in manifest.get(split) or []]


def held_texts(manifest):
    """(whole, pieces) of every held-out input, reference answer and rejected output of this manifest, folded. `whole`
    holds a string value itself, a structured value as its JSON text (compact and spaced) and each string inside it;
    `pieces` holds every MIN_SHARED_TEXT-character piece of those strings. The JSON text gives no pieces: the keys and
    punctuation that the cases of one task share would match lessons about the other cases."""
    whole, pieces = set(), set()
    for _, case in held_out(manifest):
        values = [case["input"], *([case["expected"]] if "expected" in case else []),
                  *(row["output"] for row in case.get("rejected") or () if isinstance(row, dict) and "output" in row)]
        for value in values:
            strings = {*map(_fold, _strings(value))}
            found = strings if isinstance(value, str) else {*strings, *map(_fold, (
                json.dumps(value, ensure_ascii=False), json.dumps(value, ensure_ascii=False, separators=(",", ":"))))}
            whole.update(text for text in found if len(text) >= MIN_HELD_TEXT)
            for text in strings:
                pieces.update(text[i:i + MIN_SHARED_TEXT] for i in range(len(text) - MIN_SHARED_TEXT + 1))
    return whole, pieces


def quotes(folded, held):
    whole, pieces = held
    return (any(text in folded for text in whole)
            or any(folded[i:i + MIN_SHARED_TEXT] in pieces for i in range(len(folded) - MIN_SHARED_TEXT + 1)))


def recall_checked(store, run_id, manifest):
    """(lessons from other runs, newest first, number withheld). A store without memory yields none. A lesson whose
    `sources` include the key of a held-out input of this manifest came from a run that saw that case and is withheld,
    paraphrased or not. Lessons are also role text about other runs' cases; one that quotes a held-out value of this
    manifest, whole or a MIN_SHARED_TEXT-character piece of it, is withheld whole. A lesson written before sources were
    kept is judged by its text alone. Not caught: a paraphrase of a held-out case whose input differs from every case
    the writing run saw by more than spacing and letter case. No returned lesson carries its sources."""
    config = memory_config(manifest)
    if config is None:
        return [], 0
    project = manifest["project"]
    lessons = store.recall(run_id, RECALL_WINDOW, project=project if config["scope"] == "project" else None)
    held, hidden = held_texts(manifest), [case for _, case in held_out(manifest)]
    # A folded key that this manifest also shows in design or dev separates two of its own cases by spacing or letter
    # case only, as in a trimming task: there only the input as written names the held-out case.
    held_keys = _keys(hidden, exact=True) | _keys(hidden, exact=False) - _keys(_seen(manifest), exact=False)
    # The keys are hex text, which could contain a short held-out value; the quote filter reads only the role text.
    kept = [{key: value for key, value in row.items() if key != "sources"} for row in lessons
            if not held_keys & set(row.get("sources") or ())]
    kept = [row for row in kept if not quotes(_fold("\n".join(_strings(row))), held)]
    return [lesson if (config.get("reuse_repairs") and lesson.get("metric") == manifest.get("metric", "semantic"))
            else {key: value for key, value in lesson.items() if key != "repair_template"}
            for lesson in kept], len(lessons) - len(kept)


def remember(store, run_id, manifest, rd, metric, parent):
    config = memory_config(manifest)
    if config is None:
        return
    scopes = {case["id"]: case.get("scope") for case in manifest["dev"]} if config.get("reuse_repairs") else None
    sources = sorted(_keys(_seen(manifest), exact=True) | _keys(_seen(manifest), exact=False))
    store.remember(run_id, rd["round"], manifest["project"],
                   [{**lesson, "sources": sources}
                    for lesson in lessons_from_round(rd, manifest["project"], metric, parent, repair_scopes=scopes)])
