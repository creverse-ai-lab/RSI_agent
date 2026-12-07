"""Check isolation of §10.2 independent audits and paired behavioral controls."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock

from rsi.frozen_pool import (audit_frozen_pool, compare_frozen_pool, freeze_development_pool,
                          select_frozen_pool, validate_frozen_pool)


class FrozenPoolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        example = json.loads((Path(__file__).resolve().parents[1] / "examples/frozen-pool.json").read_text())
        self.spec, self.pool = example["spec"], example["pool"]

    async def test_opposite_choices_on_frozen_outputs_with_hidden_independent_labels(self):
        row = self.pool[0]
        del row["outputs"]["v4"], row["labels"]["v4"]
        row["checks"] = [check for check in row["checks"] if check["kind"] != "INV"]
        outputs = row["outputs"]
        seen = []
        async def call(role, payload):
            self.assertIn(role, ("R9", "R9_reference"))
            self.assertEqual(set(payload), {"input", "expected", "output", "spec"})
            self.assertEqual(payload["spec"], self.spec)
            seen.append((role, payload["output"]))
            best = outputs["v2"] if role == "R9" else outputs["v3"]
            ok = payload["output"] == best
            grade = {"readiness":"ready" if ok else "edit", "score": 1 if ok else 0.4, "reason":"checked",
                     "violations": [] if ok else ["MARK"]}
            if role == "R9":
                grade["assessments"] = [{"id":"MARK", "observation":"checked occurrence",
                                         "status":"met" if ok else "unmet"},
                                        {"id":"TEXT", "observation":"preserved", "status":"met"}]
            return grade
        locked = await select_frozen_pool(call, self.spec, self.pool)
        self.assertNotIn("labels", locked)
        self.assertEqual(locked["selectors"]["current"][row["id"]]["selected"], ["v2"])
        self.assertEqual(len(seen), 6)
        report = audit_frozen_pool(self.pool, locked)
        self.assertEqual(report["summary"]["current"]["outcomes"], {"selected_acceptable": 1})
        self.assertEqual(report["summary"]["reference"]["outcomes"], {"selection_miss": 1})
        self.assertEqual(report["summary"]["current"]["controls"], {"pass": 3})
        self.assertEqual(report["summary"]["reference"]["false_accept_rate"], .5)
        self.assertEqual(report["summary"]["reference"]["false_reject_rate"], 1)
        self.assertEqual(report["paired"]["accuracy_delta"], 1)
        self.assertEqual(report["paired"]["both_independently_scored"], 1)
        modified = deepcopy(self.pool)
        modified[0]["outputs"]["v2"] += "changed after selection"
        with self.assertRaisesRegex(ValueError, "different frozen"):
            audit_frozen_pool(modified, locked)

    async def test_missing_partial_duplicate_and_tied_outputs(self):
        def case(key, outputs, labels):
            return {"id":key, "input":key, "expected":"pass", "outputs":outputs, "labels":labels}
        pool = [case("empty", {}, {}),
                case("single", {"a":"pass"}, {"a":"acceptable"}),
                case("failed", {"a":"x","b":"y"}, {"a":"unacceptable","b":"unacceptable"}),
                case("partial", {"a":"x","b":"y"}, {"a":"unacceptable"}),
                case("tied", {"a":"x","b":"y"}, {"a":"acceptable","b":"unacceptable"}),
                case("duplicates", {"a":"pass","b":"pass","c":"z"}, {"b":"acceptable"})]
        pool[-1]["checks"] = [{"kind":"INV", "before":"a","after":"b"}]
        call = AsyncMock(side_effect=AssertionError("Exact evaluation must not call a model"))
        report = await compare_frozen_pool(call, {"metric":"exact"}, pool)
        call.assert_not_awaited()
        summary = report["audit"]["summary"]["current"]
        self.assertEqual(summary["outcomes"], {"no_outputs":1, "no_alternative":1, "generation_miss":1,
                                               "unknown":1, "abstained":1,"selected_acceptable":1})
        self.assertEqual(summary["controls"], {"pass":1})
        self.assertEqual(summary["counts"]["outputs"], 9)
        self.assertEqual(report["locked"]["selectors"]["current"]["duplicates"]["selected"], ["a","b"])

    async def test_errors_are_inconclusive_and_not_counted_as_rejections(self):
        result = await compare_frozen_pool(AsyncMock(side_effect=RuntimeError("budget exhausted")),
                                           self.spec, self.pool)
        summary = result["audit"]["summary"]["current"]
        self.assertEqual(summary["audit_coverage"], 0)
        self.assertIsNone(summary["false_reject_rate"])
        self.assertEqual(summary["controls"], {"inconclusive":4})
        self.assertEqual(summary["outcomes"], {"abstained":1})

    def test_development_snapshot_excludes_final_and_retains_grade_errors(self):
        cases = [{"id":"dev","input":"q","expected":"r","review":"private","source_id":"source"}]
        arms = {"armA":{"runs":{"dev":{"output":"text","error":"grade error"}, "final":{"output":"heldout"}}},
                "armB":{"runs":{"dev":{"output":None,"execution_error":"task failed"}}}}
        self.assertEqual(freeze_development_pool(cases, arms),
                         [{"id":"dev","input":"q","expected":"r","source_id":"source","outputs":{"armA":"text"}}])
        for data in [[{"id":"a","input":"q","outputs":{},"labels":{"v1":"unacceptable"}}],
                     [{"id":"b","input":"q","outputs":{"a":1,"b":1},"labels":{"a":"acceptable","b":"unacceptable"}}]]:
            with self.assertRaises(ValueError):
                validate_frozen_pool(data)
