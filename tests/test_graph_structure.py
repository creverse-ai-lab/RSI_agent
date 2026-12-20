"""The LangGraph shape: a subgraph per case, Send fan-out per round, and approval by interrupt."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from rsi.case_graph import build_case_graph
from rsi.cases import new_case_result
from rsi.session import decide, graph_db, open_checkpointer, run_to_review, thread
from rsi.store import Store
from rsi.workflow import build_graph
from .test_workflow import RoleFixture

HAS_SQLITE_SAVER = importlib.util.find_spec("langgraph.checkpoint.sqlite") is not None


def trim_manifest(**updates):
    manifest = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
    return {**manifest, **updates}


class EdgeMapTest(unittest.TestCase):
    def test_every_phase_a_node_commits_has_an_edge(self):
        # A node that saves a phase its conditional edge does not list fails the run with a KeyError.
        with tempfile.TemporaryDirectory() as d, Store(Path(d, "db")) as store:
            graph = build_graph(RoleFixture(), trim_manifest(), store, "run", None, 2).get_graph()
        edges = {(edge.source, edge.target) for edge in graph.edges}
        for source, targets in {"specify": ("axis_review", "baseline"), "baseline": ("learn_checks", "swarm"),
                                "swarm": ("case", "collect", "finalize"), "audit_rubric": ("rescore", "verify_evaluator"),
                                "select": ("swarm", "held_diagnostics", "finalize"),
                                "held_diagnostics": ("swarm", "held_diagnostics", "finalize"),
                                "pool_select": ("generate_controls", "pool_audit")}.items():
            for target in targets:
                self.assertIn((source, target), edges)


class CaseGraphTest(unittest.IsolatedAsyncioTestCase):
    CASE = {"id": "leading", "input": {"text": "  Blue Door"}, "expected": "Blue Door"}
    BASE = {"steps": [{"id": "draft", "op": "select", "sources": ["input"], "arg": "text"}]}
    RUN = {"output": "  Blue Door", "trace": [{"id": "draft", "op": "select", "inputs": {"input": {"text": "  Blue Door"}},
                                                "output": "  Blue Door"}],
           "grade": {"score": 0, "violations": ["G1"], "readiness": "edit", "reason": "leading space"}}
    SPEC = {"guide": "trim", "metric": "exact", "requirements": [], "preferences": [], "research_features": {}}

    def payload(self):
        return {"spec": self.SPEC, "case": self.CASE, "base": self.BASE, "baseline_run": self.RUN, "history": [],
                "remaining": 100, "experience": [], "result": new_case_result(self.CASE)}

    async def run_pipeline(self, pipeline, case_input, **options):
        from rsi.pipeline import execute
        return await execute(None, pipeline, case_input, **options)

    async def test_stages_run_as_nodes_in_order_and_skip_repair_when_nothing_is_queued(self):
        graph = build_case_graph(RoleFixture(), self.run_pipeline)
        self.assertEqual(set(graph.get_graph().nodes) - {"__start__", "__end__"},
                         {"diagnose", "plan", "route", "repair", "finish"})
        visited = [name async for update in graph.astream(self.payload(), stream_mode="updates") for name in update]
        self.assertEqual(visited, ["diagnose", "plan", "route", "repair", "finish"])

        class Keeper(RoleFixture):
            async def __call__(self, role, p):
                if role == "R3" and p["mode"] == "overview":
                    return {"lenses": []}
                return await super().__call__(role, p)

        visited = [name async for update in graph_for(Keeper(), self).astream(self.payload(), stream_mode="updates")
                   for name in update]
        self.assertEqual(visited, ["diagnose", "plan", "route", "finish"])

    async def test_a_failing_stage_records_the_failure_and_still_finishes(self):
        class Broken(RoleFixture):
            async def __call__(self, role, p):
                if role == "R6" and "mode" not in p:
                    raise RuntimeError("router unavailable")
                return await super().__call__(role, p)

        state, visited = None, []
        async for update in graph_for(Broken(), self).astream(self.payload(), stream_mode="updates"):
            for name, value in update.items():
                visited.append(name)
                state = value
        self.assertEqual(visited, ["diagnose", "plan", "route", "finish"])
        result = state["result"]
        self.assertTrue(result["incomplete"])
        self.assertIn("router unavailable", result["reason"])
        self.assertEqual((result["candidate"], result["repair_outcome"]), (None, "unattempted"))
        self.assertTrue(result["items"])  # the findings made before the failure are kept


def graph_for(call, test):
    return build_case_graph(call, test.run_pipeline)


class FanOutTest(unittest.IsolatedAsyncioTestCase):
    async def stream(self, call, manifest):
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            record = store.begin("test", manifest, {})
            graph = build_graph(call, manifest, store, record["id"], None, 1)
            visited = [name async for update in graph.astream({"checkpoint": {}}, stream_mode="updates")
                       for name in update]
            return visited, store.get(record["id"])["checkpoint"]

    async def test_each_scheduled_case_is_its_own_node_run_between_swarm_and_collect(self):
        visited, cp = await self.stream(RoleFixture(), trim_manifest(case_slots_per_round=2))
        start = visited.index("swarm")
        self.assertEqual(visited[start:start + 5], ["swarm", "case", "case", "collect", "compare"])
        self.assertEqual([c["route"] for c in cp["rounds"][0]["cases"]], ["change", "keep"])
        nodes = set(build_graph(RoleFixture(), trim_manifest(), None, "r", None, 1).get_graph().nodes)
        self.assertLessEqual({"swarm", "case", "collect", "redesign", "few_shot"}, nodes)
        self.assertNotIn("step_search", nodes)
        self.assertNotIn("approval", nodes)

    async def test_slots_limit_the_fan_out_and_a_crashed_case_does_not_lose_the_round(self):
        visited, cp = await self.stream(RoleFixture(), trim_manifest(case_slots_per_round=1))
        self.assertEqual(visited.count("case"), 1)
        self.assertEqual([c["route"] for c in cp["rounds"][0]["cases"]], ["change", "unscheduled"])

        import rsi.workflow as workflow
        original = workflow.build_case_graph

        def exploding(call, run_pipeline, limit):
            graph = original(call, run_pipeline, limit)

            class Wrapper:
                async def ainvoke(self, payload):
                    if payload["case"]["id"] == "leading":
                        raise RuntimeError("subgraph crashed")
                    return await graph.ainvoke(payload)
            return Wrapper()

        workflow.build_case_graph = exploding
        try:
            visited, cp = await self.stream(RoleFixture(), trim_manifest(case_slots_per_round=2))
        finally:
            workflow.build_case_graph = original
        rows = {c["case_id"]: c for c in cp["rounds"][0]["cases"]}
        self.assertEqual((rows["leading"]["route"], rows["leading"]["reason"]), ("error", "subgraph crashed"))
        self.assertEqual(rows["already-clean"]["route"], "keep")
        self.assertEqual(visited.count("case"), 2)


class ApprovalTest(unittest.IsolatedAsyncioTestCase):
    async def test_the_graph_pauses_for_a_person_and_resumes_on_the_same_thread(self):
        manifest = trim_manifest()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            record = store.begin("test", manifest, {"rounds": 2})
            run_id = record["id"]
            graph = build_graph(RoleFixture(), manifest, store, run_id, None, 2, checkpointer=InMemorySaver())
            self.assertIn("approval", graph.get_graph().nodes)
            request = await run_to_review(graph, run_id, {}, persistent=True)
            self.assertEqual((request["run_id"], request["choices"], request["release_blocked"]),
                             (run_id, ["approve", "hold", "reject"], False))
            self.assertEqual(request["pipeline"], store.get(run_id)["checkpoint"]["pipeline"])
            self.assertEqual(store.get(run_id)["status"], "pending")
            self.assertIsNone(store.approved("test"))
            self.assertEqual((await graph.aget_state(thread(run_id))).next, ("approval",))

            held = await graph.ainvoke(Command(resume="hold"), config=thread(run_id))
            self.assertEqual(store.get(run_id)["status"], "held")
            self.assertTrue(held["__interrupt__"])  # a hold waits again for the final decision
            self.assertEqual((await graph.aget_state(thread(run_id))).next, ("approval",))

            # A refused answer is reported in the next request and does not block a later valid one.
            refused = await graph.ainvoke(Command(resume="maybe"), config=thread(run_id))
            self.assertIn("approve, hold or reject", refused["__interrupt__"][0].value["error"])
            self.assertEqual(store.get(run_id)["status"], "held")

            done = await graph.ainvoke(Command(resume="approve"), config=thread(run_id))
            self.assertNotIn("__interrupt__", done)
            self.assertEqual(store.get(run_id)["status"], "approved")
            self.assertEqual(store.approved("test")["steps"][-1]["op"], "strip")
            self.assertEqual((await graph.aget_state(thread(run_id))).next, ())

    @unittest.skipUnless(HAS_SQLITE_SAVER, "langgraph-checkpoint-sqlite is not installed")
    async def test_a_later_process_resumes_the_paused_thread_from_its_own_file(self):
        manifest = trim_manifest()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "runs.sqlite")) as store:
            self.assertEqual(graph_db(store.path).name, "runs.graph.sqlite")
            record = store.begin("test", manifest, {"rounds": 2})
            run_id = record["id"]
            async with open_checkpointer(store.path) as saver:
                graph = build_graph(RoleFixture(), manifest, store, run_id, None, 2, checkpointer=saver)
                self.assertIsNotNone(await run_to_review(graph, run_id, {}, persistent=True))
            self.assertTrue(graph_db(store.path).is_file())
            # Nothing of the first graph object survives; only the two files do.
            self.assertEqual((await decide(store, store.path, run_id, "hold"))["status"], "held")
            with self.assertRaisesRegex(ValueError, "approve, hold or reject"):
                await decide(store, store.path, run_id, "later")
            self.assertEqual(store.get(run_id)["status"], "held")
            self.assertEqual((await decide(store, store.path, run_id, "approve"))["status"], "approved")
            self.assertEqual(store.approved("test")["steps"][-1]["op"], "strip")

            legacy = store.begin("legacy", {**manifest, "project": "legacy"}, {})
            await build_graph(RoleFixture(), {**manifest, "project": "legacy"}, store, legacy["id"], None, 1).ainvoke(
                {"checkpoint": {}})
            self.assertEqual((await decide(store, store.path, legacy["id"], "reject"))["status"], "rejected")

    @unittest.skipUnless(HAS_SQLITE_SAVER, "langgraph-checkpoint-sqlite is not installed")
    async def test_an_answer_that_is_not_a_string_never_blocks_the_decision(self):
        manifest = trim_manifest()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "runs.sqlite")) as store:
            run_id = store.begin("test", manifest, {"rounds": 2})["id"]
            async with open_checkpointer(store.path) as saver:
                graph = build_graph(RoleFixture(), manifest, store, run_id, None, 2, checkpointer=saver)
                await run_to_review(graph, run_id, {}, persistent=True)
                for answer in (["approve"], {"a": 1}, None, 1):
                    with self.subTest(answer=answer), self.assertRaisesRegex(ValueError, "approve, hold or reject"):
                        await decide(store, store.path, run_id, answer)
                # A thread that an older version resumed with a list replays it first on every resume.
                refused = await graph.ainvoke(Command(resume=["approve"]), config=thread(run_id), durability="exit")
                self.assertIn("approve, hold or reject", refused["__interrupt__"][0].value["error"])
            self.assertEqual(store.get(run_id)["status"], "pending")
            self.assertEqual((await decide(store, store.path, run_id, "hold"))["status"], "held")
            self.assertEqual((await decide(store, store.path, run_id, "reject"))["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
