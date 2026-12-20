"""Run the real graph against deterministic role replies, without Azure credentials."""
import asyncio
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.__main__ import review
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest


def planning_reply(role, payload):
    if role == "R6" and payload.get("mode") == "plan_confirmed_items":
        return {"repair_plans": {row["id"]: {"step": row["step"] or payload["pipeline"]["steps"][-1]["id"],
                "action": "Apply the guide's correction at the indicated component",
                "expected_behavior": "The reported discrepancy is resolved", "falsifier": "The discrepancy persists",
                "new_component_role": "Append an output transformation if authorized"}
                for row in payload["checklist"]}}
    if role == "PLAN_REVIEW":
        return {"items": [{"id": row["id"], "status": "aligned", "reason": "Targets the guide and component"}
                          for row in payload["items"]]}
    return None


class RoleFixture:
    remaining = 200

    def __init__(self):
        self.calls = []

    def pair_verdict(self, p, meets_criterion):
        a, b = (meets_criterion(p[label]) for label in ("A", "B"))
        return {"winner": "tie" if a == b else "A" if a else "B",
                "A": "ready" if a else "edit", "B": "ready" if b else "edit", "reason": "compare"}

    def single_grade(self, spec, failed):
        return {"score": int(not failed), "readiness": "edit" if failed else "ready",
                "violations": failed, "reason": "compared with the expected text",
                "assessments": [{"id": item["id"], "status": "unmet" if item["id"] in failed else "met",
                                 "observation": "compared spacing at the relevant boundary"}
                                for item in spec.get("scoring_sheet", [])]}

    async def __call__(self, role, p):
        await asyncio.sleep(0)
        self.calls.append((role, deepcopy(p)))
        if (reply := planning_reply(role, p)) is not None:
            return reply
        if role == "R1":
            return {"requirements": [{"id": "G1", "requirement": "trim outside",
                                      "question": "Is outside whitespace present?",
                                      "scoring_rule": "Neither boundary may contain whitespace."}]}
        if role == "R2":
            return {"preferences": []}
        if role == "R3":
            if p["mode"] == "required_facts":
                return {"facts": []}
            if p["mode"] == "backward":
                return {"feedback": []}
            if p["mode"] == "overview":
                return {"lenses": ["format"] if p["actual"]["output"] != p["case"]["expected"] else []}
            return {"items": [{"claim": "outside whitespace", "evidence": "actual starts with a space",
                               "alternative": "input routing", "need": "format", "step": "draft"}]}
        if role in ("R4", "R5"):
            if role == "R5" and p.get("inspect_prerequisites"):
                return {"status": "possible", "reason": "runtime text and strip are available",
                        "prerequisites": {"subgoal": "trim the text", "runtime_fact": "visible outer whitespace",
                                          "fact_status": "available", "operation": "strip", "operation_status": "available"}}
            return {"status": "confirmed" if role == "R4" else "possible", "reason": "visible whitespace"}
        if role == "R6":
            ids = [i["id"] for i in p["checklist"]]
            return {"expected_behavior": "trim outside", "risk": "lose internal spacing",
                    "component_roles": {k["id"]: "adjust transformation" for k in p["pipeline"]["steps"]},
                    "new_component_role": "apply formatting", "preserve": [], "route": "change" if ids else "keep", "ids": ids, "reason": "check trimming",
                    "hypothesis": "trimming generalizes", "falsifier": "loss of internal whitespace"}
        if role == "R7":
            if p["mode"] == "initial":
                return {"pipeline": {"steps": [{"id": "draft", "op": "select", "arg": "text", "sources": ["input"]}]}}
            step = {"id": "finish", "op": "strip", "sources": ["draft"], "arg": ""}
            return {"edits": [{"index": 1, "before": None, "after": step}], "check": "check output",
                    "reason": "trim only outside"}
        if role == "R8":
            return {"items": [{"id": i["id"], "status": "reflected", "reason": "replay succeeds"}
                              for i in p["checklist"]], "side_effects": []}
        if role in ("R9", "R9_reference"):
            if p.get("mode") == "pair":
                return self.pair_verdict(p, lambda output: output == p["expected"])
            equal = p["output"] == p["expected"]
            return self.single_grade(p["spec"], [] if equal else ["G1"])
        if role == "R10":
            return {"reason": "coverage sufficient", "proposals": [], "unresolved": []}
        if role == "CONTROL":
            return {"status": "skip", "reason": "No separate control for this fixture"}
        raise AssertionError(role)


class WorkflowTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        self.manifest.pop("pipeline")
        self.manifest["metric"] = "semantic"

    async def test_real_graph_all_roles_and_human_release(self):
        call = RoleFixture()
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin("test", self.manifest, {"rounds": 3})
            app = build_graph(call, self.manifest, store, rec["id"], None, 3)
            await app.ainvoke({"checkpoint": {}})
            cp = store.get(rec["id"])["checkpoint"]
            self.assertEqual(store.get(rec["id"])["status"], "pending")
            self.assertIsNone(store.approved("test"))
            self.assertEqual(len(cp["rounds"]), 2)
            cases = cp["rounds"][0]["cases"]
            self.assertEqual([c["route"] for c in cases], ["change", "keep"])
            self.assertEqual(set(cp["final"]["baseline"]), {"held-out"})
            self.assertEqual(cp["runs"]["leading"]["grade"]["score"], 1)
            self.assertEqual(cp["pipeline"]["steps"][-1]["op"], "strip")
            self.assertEqual({r for r, _ in call.calls}, {f"R{i}" for i in range(1, 11)} | {"PLAN_REVIEW"})
            for role, p in call.calls:
                if role == "R9":
                    fields = {"mode", "A", "B"} if p.get("mode") == "pair" else {"output"}
                    self.assertEqual(set(p), {"input", "expected", "spec", "execution"} | fields)
                else:
                    self.assertNotIn("Red  Room", json.dumps(p))
                if role == "R9_reference":
                    self.assertEqual(set(p), {"input", "expected", "spec", "output"})
                if role == "R5":
                    self.assertNotIn("expected", p)
                    self.assertNotIn("spec", p)
            store.decide(rec["id"], "approve")
            self.assertEqual(cp["pipeline"], store.approved("test"))
            revised = {**self.manifest, "guide": "new guide"}
            fresh = store.begin("test", revised, {"rounds": 3})
            self.assertEqual(fresh["checkpoint"], {})
            self.assertEqual(fresh["approved_pipeline"], cp["pipeline"])

    async def test_exact_run_stops_once_every_development_case_matches(self):
        results = {}
        for metric in ("exact", "semantic"):
            call = RoleFixture()
            manifest = {**self.manifest, "metric": metric}
            with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
                rec = store.begin("test", manifest, {"rounds": 3})
                await build_graph(call, manifest, store, rec["id"], None, 3).ainvoke({"checkpoint": {}})
                results[metric] = store.get(rec["id"])["checkpoint"]["rounds"]
        # Exact: round 1 solves both cases, so no round re-diagnoses them. Semantic keeps its own rule.
        self.assertEqual([rd["solved"] for rd in results["exact"]], [True])
        self.assertEqual([rd["solved"] for rd in results["semantic"]], [False, False])

    async def test_a_run_saved_at_the_removed_step_search_stage_resumes(self):
        call = RoleFixture()
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            rec = store.begin("test", self.manifest, {"rounds": 1})
            app = build_graph(call, self.manifest, store, rec["id"], None, 1)
            async for _ in app.astream({"checkpoint": {}}):
                if store.get(rec["id"])["checkpoint"].get("phase") == "audit_rubric":
                    break
            saved = {**store.get(rec["id"])["checkpoint"], "phase": "step_search"}
            await build_graph(call, self.manifest, store, rec["id"], None, 1).ainvoke({"checkpoint": saved})
            self.assertEqual(store.get(rec["id"])["checkpoint"]["phase"], "review")

    async def test_evaluator_comparison_runs_only_with_labels_or_on_request(self):
        for extra, compared in (({}, False), ({"compare_evaluators": True}, True)):
            call = RoleFixture()
            manifest = {**self.manifest, **extra}
            with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
                rec = store.begin("test", manifest, {"rounds": 1})
                await build_graph(call, manifest, store, rec["id"], None, 1).ainvoke({"checkpoint": {}})
                cp = store.get(rec["id"])["checkpoint"]
            self.assertEqual(bool(cp["locked_selectors"]), compared)
            self.assertEqual("R9_reference" in {r for r, _ in call.calls}, compared)
            self.assertNotIn("CONTROL", {r for r, _ in call.calls})
            self.assertTrue(cp["frozen_pool"])

    async def test_observation_loop_stops_at_three_and_resumes_completed_stage(self):
        class Observer(RoleFixture):
            async def __call__(self, role, payload):
                if role == "R6" and not payload.get("mode"):
                    return {"route": "observe", "ids": [i["id"] for i in payload["checklist"]], "reason": "repeat probe",
                            "hypothesis": "intermittent issue", "falsifier": "stable output"}
                return await super().__call__(role, payload)

        call = Observer()
        m = self.manifest
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            record = store.begin("test", m, {})
            app = build_graph(call, m, store, record["id"], None, 3, patience=3)
            # Simulate a process stopping just after the baseline checkpoint.
            async for _ in app.astream({"checkpoint": {}}):
                if store.get(record["id"])["checkpoint"].get("phase") == "swarm":
                    break
            cp = store.get(record["id"])["checkpoint"]
            self.assertEqual(cp["rounds"], [])
            await app.ainvoke({"checkpoint": cp})
            final = store.get(record["id"])["checkpoint"]
            self.assertEqual([r["round"] for r in final["rounds"]], [1, 2, 3])
            self.assertEqual(sum(role == "R1" for role, _ in call.calls), 1)
            self.assertTrue(all("observation" in c for r in final["rounds"] for c in r["cases"]))

    async def test_rounds_without_improvement_stop_and_ask_for_a_person(self):
        class Observer(RoleFixture):
            async def __call__(self, role, payload):
                if role == "R6" and not payload.get("mode"):
                    return {"route": "observe", "ids": [i["id"] for i in payload["checklist"]], "reason": "repeat probe",
                            "hypothesis": "intermittent issue", "falsifier": "stable output"}
                return await super().__call__(role, payload)

        async def run(call, manifest, rounds, **options):
            with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
                record = store.begin("test", manifest, {})
                await build_graph(call, manifest, store, record["id"], None, rounds, **options).ainvoke({"checkpoint": {}})
                return store.get(record["id"])

        # Default patience: two rounds in a row without a better score end the run before the round limit.
        record = await run(Observer(), self.manifest, 6)
        cp = record["checkpoint"]
        self.assertEqual([(r["round"], r["improved"]) for r in cp["rounds"]], [(1, False), (2, False)])
        attention = cp["human_attention"]
        self.assertEqual((attention["kind"], attention["rounds_without_improvement"], attention["patience"], attention["round"]),
                         ("no_improvement", 2, 2, 2))
        self.assertIn("2회차 연속 개선되지 않아", attention["reason"])
        self.assertEqual(review(record)["human_attention"], attention)
        self.assertEqual(record["status"], "pending")  # it still goes to a person's review
        self.assertEqual(len((await run(Observer(), self.manifest, 6, patience=1))["checkpoint"]["rounds"]), 1)
        self.assertEqual(len((await run(Observer(), self.manifest, 6, patience=4))["checkpoint"]["rounds"]), 4)
        # An improving round resets the count, and a pipeline with nothing left to fix is not a stall.
        cp = (await run(RoleFixture(), self.manifest, 6, patience=1))["checkpoint"]
        self.assertEqual([r["improved"] for r in cp["rounds"]], [True, False])
        self.assertNotIn("human_attention", cp)
        for bad in (0, "2", -1):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "patience"):
                build_graph(RoleFixture(), self.manifest, None, "r", None, 3, patience=bad)
        with self.assertRaisesRegex(ValueError, "between 1 and 10"):
            build_graph(RoleFixture(), self.manifest, None, "r", None, 11)

    async def test_missing_audit_cannot_promote_a_candidate(self):
        class MissingAudit(RoleFixture):
            async def __call__(self, role, payload):
                if role == "R8":
                    return {"items": [], "side_effects": []}
                return await super().__call__(role, payload)

        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            record = store.begin("test", self.manifest, {})
            app = build_graph(MissingAudit(), self.manifest, store, record["id"], None, 1)
            await app.ainvoke({"checkpoint": {}})
            cp = store.get(record["id"])["checkpoint"]
            self.assertEqual(cp["pipeline"], cp["initial"])
            self.assertEqual(cp["rounds"][0]["candidates"], {})
            case = cp["rounds"][0]["cases"][0]
            self.assertTrue(case["incomplete"])
            self.assertIn("R8", case["reason"])

    def test_split_leakage(self):
        for field in ["id", "input", "source_id"]:
            m = deepcopy(self.manifest)
            m["design"][0][field] = m["dev"][0][field] = "collision"
            with self.assertRaises(ValueError):
                validate_manifest(m)

    def test_case_and_step_ids_must_equal_their_trimmed_form(self):
        for key in (" ", " dev", "dev "):
            m = deepcopy(self.manifest)
            m["dev"][0]["id"] = key
            with self.subTest(case=key), self.assertRaisesRegex(ValueError, "invalid or duplicate case id"):
                validate_manifest(m)
        m = {**deepcopy(self.manifest), "pipeline": {"steps": [{"id": "draft ", "op": "select", "sources": ["input"], "arg": "text"}]}}
        with self.assertRaisesRegex(ValueError, "step ids must not start or end with spaces"):
            validate_manifest(m)
