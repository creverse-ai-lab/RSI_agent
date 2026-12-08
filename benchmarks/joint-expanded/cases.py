"""Synthetic cases in fixed design, development and held-out order. No model calls."""
from itertools import chain


def task(name, guide, initial, rows):
    rows = list(rows)
    assert len(rows) == 16
    manifest = {
        "project": name, "guide": guide, "metric": "exact", "research_features": "baseline",
        "case_slots_per_round": 1,
        "pipeline": {"steps": [{"id": "answer", "op": "llm", "sources": ["input"], "arg": initial}]},
    }
    for split, group in (("design", rows[:2]), ("dev", rows[2:6]), ("final", rows[6:])):
        manifest[split] = [{"id": f"{split}-{i}", "input": data, "expected": expected}
                           for i, (data, expected) in enumerate(group, 1)]
    return manifest


def intervals():
    cases = [
        [[1, 4]], [[2, 5], [3, 6]],
        [[0, 4], [2, 7]], [], [[8, 8]], [[1, 3], [5, 8]],
        [[-5, -2], [-3, 1]], [[4, 7], [7, 10]], [[2, 9], [4, 5]],
        [[3, 6], [3, 6]], [[1, 2], [8, 8]], [[0, 3], [7, 10], [2, 8]],
        [[9, 11], [1, 4]], [[3, 3], [0, 0]], [[0, 8], [2, 10], [4, 12]],
        [[-2, 0], [2, 4], [1, 3]],
    ]
    for pairs in cases:
        yield {"spans": pairs}, len(set(chain.from_iterable(range(a, b) for a, b in pairs)))


def revisions():
    # Each record is [document, revision, status]. All identifiers and contents are synthetic.
    cases = [
        ("a", [["a", 1, "draft"]]), ("b", [["b", 3, "open"], ["b", 1, "old"]]),
        ("p", [["p", 9, "draft"], ["p", 2, "archived"]]), ("q", [["a", 5, "old"]]),
        ("r", [["r", 2, "old"], ["r", 2, "closed"]]), ("s", [["s", 0, "ready"]]),
        ("z", []), ("aa", [["ab", 8, "posted"], ["aa", 2, "draft"], ["ab", 9, "old"]]),
        ("k", [["k", 9, "old"], ["k", 10, "fresh"], ["k", 2, "later"]]),
        ("M", [["m", 5, "draft"]]), ("x", [["x", 4, "sent"], ["x", 4, "closed"], ["x", 1, "open"]]),
        ("u", [["u", 0, "new"], ["v", 4, "sent"]]), ("j", [["j", 5, "closed"], ["j", 6, "open"]]),
        ("n", [["n", 3, "a"], ["n", 2, "b"], ["n", 3, "c"]]),
        ("id-1", [["id-10", 9, "bad"], ["id-1", 1, "ok"]]),
        ("h", [["h", 11, "a"], ["H", 12, "b"], ["h", 2, "c"], ["h", 8, "d"]]),
    ]
    for target, records in cases:
        winners = [(rev, i, value) for i, (key, rev, value) in enumerate(records) if key == target]
        yield {"target": target, "records": records}, max(winners)[2] if winners else None


def overlays():
    cases = [
        ({"format": "pdf"}, {"format": "html"}), ({"a": 2}, {"a": None}),
        ({"mail": True, "size": 3}, {"mail": False}), ({}, {}), ({"old": 1}, {"new": 3}),
        ({"path": "abc"}, {"path": ""}),
        ({"x": 8, "y": 2}, {"x": 0}), ({"a": [1]}, {"a": []}), ({"u": 1}, {"v": None}),
        ({"a": 1, "b": 2}, {"a": None, "b": 0}), ({"t": True}, {}),
        ({}, {"colors": [], "active": False}), ({"labels": [1, 2]}, {"labels": [2]}),
        ({"cap": 2, "name": "a"}, {"cap": None, "name": ""}),
        ({"outer": {"a": 1, "b": 2}}, {"outer": {"b": 3}}),
        ({"x": 1, "X": 2}, {"x": None, "Y": 0}),
    ]
    for base, patch in cases:
        merged = {**base, **patch}
        yield {"base": base, "patch": patch}, {k: v for k, v in merged.items() if v is not None}


COMMON = "Use one LLM step and return just the specified JSON value. "
INTERVAL_GUIDE = COMMON + "Return the integer number of distinct unit time slots covered by any span [start,end). Each start and end is an integer. Count overlapping slots once, empty intervals cover nothing."
REVISION_GUIDE = COMMON + "Return the status string from the matching document's largest numeric revision. Records are [document, revision, status]. IDs are case-sensitive exact matches. Break revision ties by the later input position. If the target is absent return JSON null."
OVERLAY_GUIDE = COMMON + "Apply the patch to the base object at the top level. Each patch value replaces the entire old value. JSON null deletes that key. Keep false, zero, empty strings and empty arrays. Return the resulting JSON object."


def manifests():
    return [
        task("interval-coverage", INTERVAL_GUIDE, "Return the sum of end minus start for every span, counting each independently.", intervals()),
        task("document-revision", REVISION_GUIDE, "Return the status from the last listed record matching target exactly, or null if absent.", revisions()),
        task("settings-overlay", OVERLAY_GUIDE, OVERLAY_GUIDE, overlays()),
    ]
