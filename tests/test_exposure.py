import tempfile
import unittest
from pathlib import Path

from rsi.exposure import confirmation_exposure, input_set
from rsi.store import Store


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.a = [{"id": "x", "input": {"x": [True, 1]}}, {"id": "y", "input": None}]
        self.renamed = [{"id": "new", "input": None}, {"id": "old", "input": {"x": [True, 1]}}]

    def test_input_set_ignores_labels_order_and_duplicates(self):
        self.assertEqual(input_set(self.a), input_set([*self.renamed, self.a[0]]))
        self.assertNotEqual(input_set(self.a), input_set([{"input": {"x": [1, True]}}, self.a[1]]))

    def test_final_count_uses_saved_evaluations_of_any_project_and_legacy_inputs(self):
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory) / "runs.sqlite") as store:
            for i, (project, cases, reached) in enumerate([
                ("A", self.a, True), ("B", self.a, True), ("A", self.a, False), ("A", self.a[:1], True),
            ]):
                run = store.begin(project, {"project": "different", "final": cases}, {"i": i})
                store.pending(run["id"], {"pipeline": {}, "final": {"working": {"x": {"output": "ok"}}} if reached else {}})
            run = store.begin("A", {"final": self.renamed}, {"i": 4})
            current = store.final_exposure(run["id"], self.renamed)
            # Project B evaluated the same inputs, so renaming the project does not reset the count.
            self.assertEqual(current["evaluated_runs"], 3)
            store.pending(run["id"], {"pipeline": {}, "final": {"working": {}, "exposure": current}})
            self.assertEqual(store.final_exposure(run["id"], self.a), current)
            next_run = store.begin("A", {"final": self.a}, {"i": 5})
            self.assertEqual(store.final_exposure(next_run["id"], self.a)["evaluated_runs"], 4)

    def test_meta_ledger_deduplicates_iterations_and_distinguishes_legacy_history(self):
        def scenario(cases):
            return [{"manifest": {"project": "held", "final": cases}}]
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "ledger.sqlite"
            first = confirmation_exposure(scenario(self.a), [], {}, "one", db)
            old = {"holdout": ["held"], "holdout_result": {"accepted": False}}
            history = [{"iteration_id": "one", "holdout_exposure": first}, old, old]
            second = confirmation_exposure(scenario(self.renamed), history,
                                           {"rechecked": {"failed_first": ["held"]}}, "two", db)
            self.assertEqual(second["evaluated_iterations"], 2)
            self.assertEqual(second["rechecked_scenarios"], 1)
            self.assertEqual(second["legacy_name_matches_in_history"], 1)
            self.assertEqual(confirmation_exposure(scenario(self.a), [], {}, "two", db)["evaluated_iterations"], 2)
            self.assertEqual(confirmation_exposure(scenario(self.a[:1]), [], {}, "three", db)["evaluated_iterations"], 1)
