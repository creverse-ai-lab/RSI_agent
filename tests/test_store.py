import tempfile
import unittest
from pathlib import Path

from rsi.__main__ import review
from rsi.store import Store


class StoreTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "runs.db"

    def test_resume_refuses_simultaneous_worker_and_preserves_attempts(self):
        with Store(self.path) as first, Store(self.path) as second:
            run = first.begin("sample", {"b": 1, "a": 2}, {"limit": 2})
            first.save(run["id"], {"round": 1})
            self.assertEqual(first.reserve_attempt(run["id"], "R9", 2), 1)
            with self.assertRaisesRegex(ValueError, "active worker"):
                second.begin("sample", {"a": 2, "b": 1}, {"limit": 2})
        with Store(self.path) as reopened:
            resumed = reopened.begin("sample", {"a": 2, "b": 1}, {"limit": 2})
            self.assertEqual(resumed["id"], run["id"])
            self.assertEqual(resumed["checkpoint"], {"round": 1})
            self.assertEqual(reopened.reserve_attempt(run["id"], "R7", 2), 2)
            with self.assertRaisesRegex(ValueError, "exhausted"):
                reopened.reserve_attempt(run["id"], "R3", 2)
            self.assertEqual(reopened.attempts(run["id"]), 2)

    def test_new_manifest_invalidates_inflight_writer_and_pending_decision(self):
        with Store(self.path) as old, Store(self.path) as new:
            first = old.begin("sample", {"guide": "old"}, {})
            second = new.begin("sample", {"guide": "new"}, {})
            self.assertEqual(second["version"], 2)
            self.assertEqual(old.get(first["id"])["status"], "superseded")
            with self.assertRaisesRegex(ValueError, "active run"):
                old.save(first["id"], {"round": 2})
            with self.assertRaisesRegex(ValueError, "active run"):
                old.reserve_attempt(first["id"], "R4", 100)
            new.pending(second["id"], {"pipeline": {"steps": []}})
            third = old.begin("sample", {"guide": "new"}, {"new": "model-config"})
            self.assertEqual(third["version"], 3)
            with self.assertRaisesRegex(ValueError, "supersedes"):
                new.decide(second["id"], "approve")
            self.assertIsNone(new.approved("sample"))

    def test_human_decisions_keep_or_replace_approved_pipeline(self):
        with Store(self.path) as store:
            run = store.begin("sample", {"guide": "first"}, {})
            with self.assertRaises(ValueError):
                store.decide(run["id"], "approve")
            first_pipeline = {"steps": ["first"]}
            store.pending(run["id"], {"pipeline": first_pipeline})
            self.assertIsNone(store.approved("sample"))
            self.assertEqual(store.decide(run["id"], "hold")["status"], "held")
            self.assertIsNone(store.approved("sample"))
            store.decide(run["id"], "approve")
            store.decide(run["id"], "approve")
            self.assertEqual(store.approved("sample"), first_pipeline)
            second = store.begin("sample", {"guide": "next"}, {})
            self.assertEqual(second["approved_pipeline"], first_pipeline)
            store.pending(second["id"], {"pipeline": {"steps": ["next"]}})
            store.decide(second["id"], "reject")
            with self.assertRaises(ValueError):
                store.decide(second["id"], "approve")
            self.assertEqual(store.approved("sample"), first_pipeline)
            self.assertEqual(store.begin("sample", {"guide": "next"}, {})["status"], "rejected")
            self.assertIsNone(store.approved("other-project"))

    def test_release_hold_survives_reopening_and_keeps_the_approved_pipeline(self):
        original = {"steps": ["first"]}
        working = {"steps": ["next"]}
        reason = "held-out output needs an edit"
        with Store(self.path) as store:
            first = store.begin("sample", {"guide": "first"}, {})
            store.pending(first["id"], {"pipeline": original})
            store.decide(first["id"], "approve")
            run = store.begin("sample", {"guide": "second"}, {})
            store.save(run["id"], {"phase": "select", "pipeline": working})
            self.assertIsNone(review(store.get(run["id"]))["recommended"])
            checkpoint = {"phase": "review", "pipeline": working, "release_blocked": True,
                          "final": {"release_reasons": [reason]},
                          "rounds": [{"round": 1, "selected": "next", "candidates": {},
                                      "cases": [{"case_id": "deferred", "route": "deferred",
                                                 "repair_attempted": False, "reason": "no remaining slots"}],
                                      "evaluator_checks": {"next": {"case": {"status": "unstable",
                                                                              "reason": "winner changed"}}}}]}
            store.pending(run["id"], checkpoint)
        with Store(self.path) as reopened:
            report = review(reopened.get(run["id"]))
            self.assertEqual(report["working_pipeline"], working)
            self.assertIsNone(report["recommended"])
            self.assertEqual(report["release_reasons"], [reason])
            self.assertFalse(report["rounds"][0]["cases"][0]["repair_attempted"])
            self.assertEqual(report["rounds"][0]["evaluator_checks"]["next"]["case"]["status"], "unstable")
            with self.assertRaisesRegex(ValueError, reason):
                reopened.decide(run["id"], "approve")
            self.assertEqual(reopened.decide(run["id"], "hold")["status"], "held")
            with self.assertRaisesRegex(ValueError, reason):
                reopened.decide(run["id"], "approve")
            self.assertEqual(reopened.approved("sample"), original)


if __name__ == "__main__":
    unittest.main()
