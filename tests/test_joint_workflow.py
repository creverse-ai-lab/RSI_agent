import json
import tempfile
import unittest
from pathlib import Path

from rsi.joint_search import apply_cost_objective, effective_id, profile_variants
from rsi.store import Store
from rsi.workflow import build_graph, digest
from tests.test_workflow import RoleFixture


DEFAULT = {"model": "main", "reasoning_effort": "low", "max_output_tokens": 1000}
CHEAP = {"model": "small", "reasoning_effort": "medium", "max_output_tokens": 500}


class JointFixture(RoleFixture):
    default_parameters = DEFAULT

    def __init__(self, final_expensive=False):
        super().__init__()
        self.final_expensive = final_expensive

    async def task_with_parameters(self, payload, params):
        self.calls.append(("TASK", payload))
        text = next(iter(payload["sources"].values()))["text"]
        cheap = params == CHEAP
        cost = 1 if cheap else 5
        if cheap and self.final_expensive and "Room" in text:
            cost = 9

        class Reply(dict):
            pass

        result = Reply(output=text.strip() if payload["instruction"] == "trim both ends" else text)
        result.usage = {"calls": 1, "input_tokens": 3, "output_tokens": 2,
                        "estimated_cost_range_usd": {"min": cost, "max": cost}}
        return result

    async def __call__(self, role, payload):
        if role == "TASK":
            return await self.task_with_parameters(payload, DEFAULT)
        if role == "R8":
            step = payload["candidate_pipeline"]["steps"][0]
            if step.get("parameters") == CHEAP and payload.get("profile_trial") != {
                "step_id": step["id"], "parameters": CHEAP
            }:
                raise ValueError("Missing scope for model change")
        if role == "R7" and payload.get("mode") != "initial":
            step = self.initial_step
            return {"edits":[{"index":0, "before":step, "after":{**step, "arg":"trim both ends"}}],
                    "check":"trim only outside", "reason":"apply the guide"}
        return await super().__call__(role, payload)


class JointWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def graph(self, initial_instruction, final_expensive=False):
        fixture = JointFixture(final_expensive)
        m = json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())
        fixture.initial_step = {"op":"llm", "id":"draft", "sources":["input"], "arg":initial_instruction}
        m.update(pipeline={"steps":[fixture.initial_step]}, joint_search={"profiles":[DEFAULT, CHEAP], "max_candidates":4})
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory)/"run.db") as store:
            record = store.begin("test",m,{})
            await build_graph(fixture,m,store,record["id"],None,1).ainvoke({"checkpoint":{}})
            return store.get(record["id"])["checkpoint"]

    async def test_prompt_and_model_combination_beats_either_change(self):
        cp = await self.graph("copy text")
        step = cp["pipeline"]["steps"][0]
        self.assertEqual((step["arg"],step.get("parameters")), ("trim both ends", CHEAP))
        rd = cp["rounds"][0]
        self.assertEqual(len(rd["candidates"]),3)
        self.assertEqual(rd["joint_search"]["selection_basis"], "quality_gain")
        origin = rd["joint_search"]["variants"][rd["selected"]]
        self.assertTrue(origin["repair_audits"]["leading"]["passed"])
        self.assertEqual(cp["final"]["working"]["held-out"]["output"], "Red  Room")
        self.assertFalse(cp["release_blocked"])

    async def test_cost_only_selection_requires_final_confirmation(self):
        cp = await self.graph("trim both ends", final_expensive=True)
        self.assertEqual(cp["rounds"][0]["joint_search"]["selection_basis"], "lower_measured_cost")
        self.assertTrue(cp["release_blocked"])
        self.assertIn("cost saving", str(cp["final"]["release_reasons"]))

    def test_overlapping_or_missing_cost_cannot_win_a_quality_tie(self):
        def run(lo,hi):
            return {"a":{"usage":{"estimated_cost_range_usd":{"min":lo,"max":hi}}}}
        comp = {"pairs":{"a":{"delta":0,"new_violations":[],"readiness_regressed":False}},"mean_gain":0}
        for candidate in (run(1,3), {"a":{}}):
            self.assertFalse(apply_cost_objective(comp,run(2,4),candidate)["eligible"])
        self.assertFalse(apply_cost_objective({**comp,"pairs":{"a": {"error":"ungraded"}}}, run(5,5),run(1,1))["eligible"])

    def test_round_robin_and_effective_default_dedup(self):
        step = {"id":"draft","op":"llm","sources":["input"],"arg":"original"}
        old = {"steps":[step]}
        revised = {"steps":[{**step,"arg":"repair"}]}
        identifiers = {effective_id(old,DEFAULT,digest),effective_id(revised,DEFAULT,digest)}
        variants = list(profile_variants([old,revised],[DEFAULT,CHEAP],DEFAULT,identifiers,2,digest))
        self.assertEqual([v[2]["parent"] for v in variants], [digest(old),digest(revised)])
        explicit = {"steps":[{**step,"parameters":DEFAULT}]}
        self.assertEqual(effective_id(explicit,DEFAULT,digest),effective_id(old,DEFAULT,digest))
