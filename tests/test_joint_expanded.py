import asyncio
from pathlib import Path
import runpy
import unittest

from rsi.reliability import grade_output
from rsi.workflow import validate_manifest


class ExpandedCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "benchmarks/joint-expanded/cases.py"
        cls.projects = {m["project"]: m for m in runpy.run_path(str(source))["manifests"]()}

    def test_splits_and_reference_outputs(self):
        expected = {
            "interval-coverage": [3, 4, 7, 0, 0, 5, 6, 6, 7, 3, 1, 10, 5, 0, 12, 5],
            "document-revision": ["draft", "open", "draft", None, "closed", "ready", None, "draft",
                                  "fresh", None, "closed", "new", "open", "c", "ok", "a"],
            "settings-overlay": [{"format": "html"}, {}, {"mail": False, "size": 3}, {}, {"new": 3, "old": 1},
                                 {"path": ""}, {"x": 0, "y": 2}, {"a": []}, {"u": 1}, {"b": 0},
                                 {"t": True}, {"colors": [], "active": False}, {"labels": [2]}, {"name": ""},
                                 {"outer": {"b": 3}}, {"X": 2, "Y": 0}],
        }
        for name, values in expected.items():
            manifest = self.projects[name]
            validate_manifest(manifest)
            self.assertEqual([len(manifest[k]) for k in ("design", "dev", "final")], [2, 4, 10])
            cases = manifest["design"] + manifest["dev"] + manifest["final"]
            for case, value in zip(cases, values, strict=True):
                with self.subTest(project=name, case=case["id"]):
                    grade = asyncio.run(grade_output(None, {"metric": "exact"}, case, value))
                    self.assertEqual(grade["score"], 1)

    def test_wrong_json_type_or_missing_value_is_a_failure(self):
        for expected, returned in [(None, "null"), (0, False), ({"a": False}, {}),
                                   ({"v": []}, {"v": None}), ("draft", ["draft"])]:
            with self.subTest(expected=expected):
                grade = asyncio.run(grade_output(None, {"metric": "exact"}, {"expected": expected}, returned))
                self.assertEqual(grade["score"], 0)
