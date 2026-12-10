import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from rsi.cases import review_repair
from rsi.regression_checks import learn_regression_checks, regression_failures
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from tests.test_workflow import RoleFixture


def case(case_id, value):
    return {"id": case_id, "input": {"record": {"id": case_id, "label": value}},
            "expected": {"id": case_id, "data": value}}


KEYS = {"op": "keys", "keys": ["id", "data"]}
DATA_COPY = {"op": "equals", "out": ["data"], "source": ["record", "label"]}
ID_COPY = {"op": "equals", "out": ["id"], "source": ["record", "id"]}


class RegressionCheckEnumerationTests(unittest.TestCase):
    def test_enumerates_every_supported_check_and_ignores_constant_coincidences(self):
        from rsi.regression_checks import candidate_checks
        rows = [{"input": {"record": {"id": "a", "label": 1}, "kind": "K"}, "expected": {"id": "a", "data": 1, "kind": "K"}},
                {"input": {"record": {"id": "b", "label": 2}, "kind": "K"}, "expected": {"id": "b", "data": 2, "kind": "K"}}]
        checks = candidate_checks(rows)
        self.assertEqual(checks[0], {"op": "keys", "keys": ["data", "id", "kind"]})
        copies = [(c["out"], c["source"]) for c in checks if c["op"] == "equals"]
        # "kind" is the same constant in every accepted output, so a copy from the input is not evidenced.
        self.assertEqual(copies, [(["data"], ["record", "label"]), (["id"], ["record", "id"])])
        self.assertIn({"op": "nonnull", "out": ["kind"]}, checks)

    def test_learned_checks_carry_a_concept_and_no_model_is_called(self):
        dev = [case("wrong-data", 3), case("right", 4)]
        runs = {"wrong-data": {"output": {"id": "wrong-data", "data": "3"}}, "right": {"output": dev[1]["expected"]}}
        report = learn_regression_checks([], dev, runs)
        self.assertEqual(report["checks"], [{"check_id": "regression-1", **DATA_COPY,
                                             "concept": "The output value at /data equals the input value at /record/label."}])
        self.assertEqual(regression_failures(report["checks"], dev, runs), {"wrong-data": ["regression-1"]})


class RegressionCheckDiagnosisTests(unittest.TestCase):
    def test_failed_checks_open_one_diagnosis_lens_and_become_items(self):
        from rsi.cases import diagnose
        target = case("wrong-data", 3)
        base = {"steps": [{"id": "draft", "op": "select", "sources": ["input"], "arg": "record"}]}
        checks = [{"check_id": "regression-1", **DATA_COPY, "concept": "data is copied from the record label"},
                  {"check_id": "regression-2", **ID_COPY}]
        calls = []

        async def r3(role, payload):
            calls.append(payload)
            if payload["mode"] == "overview":
                return {"lenses": []}
            return {"items": [{"claim": "data is not copied", "evidence": "regression-1 failed: data is \"3\"",
                               "alternative": "none", "need": "preserve_content", "step": "draft"}]}

        spec = {"guide": "Copy id and data.", "research_features": {}}
        run = {"output": {"id": "wrong-data", "data": "3"}, "trace": []}
        items, gaps = asyncio.run(diagnose(r3, spec, target, base, run, [], regression_checks=checks))
        self.assertEqual(gaps, [])
        self.assertEqual([(i["lens"], i["claim"]) for i in items], [("regression check failures", "data is not copied")])
        details = [c for c in calls if c["mode"] == "details"]
        self.assertEqual(len(details), 1)
        self.assertEqual(details[0]["regression_check_failures"], [checks[0]])

        calls.clear()
        good = {"output": target["expected"], "trace": []}
        asyncio.run(diagnose(r3, spec, target, base, good, [], regression_checks=checks))
        self.assertEqual([c["mode"] for c in calls], ["overview"])


class RegressionChecksTests(unittest.TestCase):
    def test_learner_filters_checks_and_detects_held_out_pilot_defects(self):
        design = [case("design", None)]
        dev = [case("wrong-data", 3), case("wrong-id", "ok"), case("extra-key", ""),
               case("failed-execution", False), case("matched", 0)]
        runs = {
            "wrong-data": {"output": {"id": "wrong-data", "data": "3"}},
            "wrong-id": {"output": {"id": "wrong", "data": "ok"}},
            "extra-key": {"output": {"id": "extra-key", "data": "", "debug": "x"}},
            "failed-execution": {"output": None, "execution_error": "no output"},
            "matched": {"output": dev[-1]["expected"]},
        }

        report = learn_regression_checks(design, dev, runs)
        self.assertEqual(report["status"], "learned")
        self.assertEqual(report["covered_mismatches"], 3)
        self.assertEqual(report["observed_mismatches"], 3)
        self.assertEqual(len(report["checks"]), 3)
        held = [case("held-null", None), case("held-zero", 0), case("held-false", False),
                case("held-object", {"codes": [1]}), case("held-correct", "")]
        held_runs = {row["id"]: {"output": row["expected"].copy()} for row in held}
        del held_runs["held-null"]["output"]["data"]
        held_runs["held-zero"]["output"]["data"] = False
        held_runs["held-false"]["output"]["data"] = 0
        held_runs["held-object"]["output"]["data"] = {"codes": [True]}
        self.assertEqual(regression_failures(report["checks"], held, held_runs), {
            "held-null": ["regression-1", "regression-2"],
            "held-zero": ["regression-2"],
            "held-false": ["regression-2"],
            "held-object": ["regression-2"],
        })

    def test_minimum_cover_can_discard_first_proposed_check(self):
        dev = [case("one", 1), case("two", 2)]
        runs = {"one": {"output": {"id": "wrong", "data": 9}},
                "two": {"output": {"id": "two", "data": 9}}}

        report = learn_regression_checks([], dev, runs)
        # The id copy catches only one of the two mismatches the data copy catches, so it is dropped.
        self.assertEqual([{k: v for k, v in c.items() if k != "concept"} for c in report["checks"]],
                         [{"check_id": "regression-1", **DATA_COPY}])
        self.assertEqual(report["covered_mismatches"], 2)

    def test_paths_use_literal_keys_and_array_indices(self):
        checks = [{"check_id": "copy", "op": "equals", "source": ["a.b", 0], "out": [0]}]
        cases = [{"id": "null", "input": {"a.b": [None]}}, {"id": "missing", "input": {"a.b": []}}]
        self.assertEqual(regression_failures(checks, cases, {
            "null": {"output": [None]}, "missing": {"output": [None]},
        }), {"missing": ["copy"]})

    def test_no_checks_without_a_mismatch_or_without_a_catching_check(self):
        row = case("same", None)
        report = learn_regression_checks([], [row], {"same": {"output": row["expected"]}})
        self.assertEqual((report["status"], report["checks"]), ("no_checks", []))
        constant = [{"id": i, "input": {"kind": "K"}, "expected": {"kind": "K"}} for i in ("a", "b")]
        report = learn_regression_checks([], constant, {"a": {"output": {"kind": "other"}}, "b": {"output": {"kind": "K"}}})
        self.assertEqual((report["status"], report["checks"]), ("no_checks", []))


class RegressionChecksWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_r8_gets_only_relevant_assertions_and_decides_the_audit(self):
        rules = [{"check_id": "data", **DATA_COPY}, {"check_id": "id", **ID_COPY}]
        current = case("current", "expected data")
        review = {"intervention": {"preserve": []}, "experiment": {"ids": ["i"]},
                  "items": [{"id": "i", "status": "applied"}]}
        recorded = []

        async def audit(role, payload):
            self.assertEqual(role, "R8")
            recorded.append(payload)
            return {"items": [{"id": "i", "status": "reflected", "reason": "verified intended behavior"}],
                    "side_effects": []}

        baseline = current["expected"]
        changed = {**baseline, "data": "different"}
        result = await review_repair(audit, {}, current, {}, {}, baseline, changed, review,
                                     regression_checks=rules)
        self.assertTrue(result["passed"])
        self.assertEqual(recorded[-1]["advisory_regression_checks"],
                         {"before_failures": [], "after_failures": ["data"], "checks": [rules[0]]})
        await review_repair(audit, {}, current, {}, {}, baseline, baseline, review, regression_checks=rules)
        self.assertNotIn("advisory_regression_checks", recorded[-1])

    async def test_reports_frozen_checks_without_using_final_feedback(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        manifest["regression_checks"] = True
        for row in manifest["design"] + manifest["dev"]:
            row["input"]["canonical"] = row["expected"]
        manifest["final"][0]["input"]["canonical"] = "Held-out private marker"
        validate_manifest(manifest)
        call = RoleFixture()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            record = store.begin("regression-checks", manifest, {"rounds": 1})
            app = build_graph(call, manifest, store, record["id"], None, 1)
            visited = [name async for update in app.astream({"checkpoint": {}}, stream_mode="updates") for name in update]
            cp = store.get(record["id"])["checkpoint"]
        # Learning is its own node between the baseline and the first round.
        self.assertEqual(visited[visited.index("baseline"):visited.index("baseline") + 3], ["baseline", "learn_checks", "swarm"])

        self.assertEqual([{k: c[k] for k in ("op", "out", "source")} for c in cp["regression_checks"]["checks"]],
                         [{"op": "equals", "out": [], "source": ["canonical"]}])
        self.assertEqual(cp["regression_checks"]["baseline_failures"], {"leading": ["regression-1"]})
        self.assertIn({"before_failures": ["regression-1"], "after_failures": [],
                       "checks": cp["regression_checks"]["checks"]},
                      [payload.get("advisory_regression_checks") for role, payload in call.calls if role == "R8"])
        self.assertNotIn("regression_checks", cp["spec"])
        candidates = cp["rounds"][0]["candidates"]
        self.assertTrue(candidates)
        self.assertTrue(any(arm["comparison"]["regression_check_failures"] == {} for arm in candidates.values()))
        self.assertEqual(cp["final"]["comparison"]["regression_check_failures"], {"held-out": ["regression-1"]})
        self.assertEqual(cp["final"]["working"]["held-out"]["grade"]["score"], 1)
        self.assertFalse(cp["release_blocked"])
        self.assertTrue(all("Held-out private marker" not in json.dumps(payload) for _, payload in call.calls))
