import json
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.joint_search import hierarchical_variants
from rsi.optimization_layers import layer_budget, layer_enabled, resolve_layers, validate_role_changes
from rsi.workflow import digest, validate_manifest
from .test_role_reward import arm, cfg
from .test_workflow import RoleFixture


def example():
    return json.loads((Path(__file__).resolve().parents[1] / "examples/trim.json").read_text())


class LayerTests(unittest.TestCase):
    def test_switches_are_independent_and_preserve_legacy(self):
        bare = {**example(), "rsi_model_search": ["a", "b"]}
        legacy = {**bare, "joint_search": {"profiles": [cfg("default")], "max_candidates": 2}}
        self.assertIs(resolve_layers(legacy), legacy)
        self.assertNotIn("joint_search", resolve_layers(bare))
        for target in (False, True):
            for roles in (False, True):
                raw = {**bare, "optimization_layers": {"cognify": target, "optimas": roles}}
                original = deepcopy(raw)
                ready = resolve_layers(raw)
                self.assertEqual(resolve_layers(ready), ready)
                self.assertEqual(raw, original)
                self.assertEqual("joint_search" in ready, target)
                self.assertEqual(layer_enabled(ready, "optimas"), roles)
                self.assertEqual(layer_budget(ready), 224 if roles else 0)
                if target:
                    self.assertEqual(len(ready["joint_search"]["profiles"]), 4)
        off = resolve_layers({**legacy, "optimization_layers": {"cognify": False}})
        self.assertNotIn("joint_search", off)

    def test_validation_must_use_independent_sources_and_inputs(self):
        target = example()
        for overlap in ("input", "source_id"):
            with self.subTest(overlap=overlap):
                validation = deepcopy(target)
                for split in ("design", "dev", "final"):
                    for case in validation[split]:
                        case.update(id="extra-" + case["id"], input={"text": "extra-" + case["id"]})
                if overlap == "input":
                    validation["dev"][0]["input"] = target["final"][0]["input"]
                else:
                    validation["dev"][0]["source_id"] = target["final"][0]["id"]
                with self.assertRaisesRegex(ValueError, "overlap"):
                    validate_manifest({**target, "rsi_model_search": ["a"],
                                    "optimization_layers": {"optimas": {"validation_project": validation}}})

    def test_task_budget_follows_the_better_measured_parent(self):
        def plan(prompt):
            return {"steps": [{"id": "draft", "op": "llm", "sources": ["input"], "arg": prompt}]}

        parents = [plan("first"), plan("second")]
        results, allocated = {}, []
        options = hierarchical_variants(parents, [cfg("a"), cfg("b"), cfg("c")], cfg("base"),
                                        set(), 3, digest, results)
        for key, candidate, origin in options:
            prompt = candidate["steps"][0]["arg"]
            allocated.append((prompt, origin["allocation"]))
            results[key] = {"comparison": {"eligible": True, "mean_gain": 0.75 if prompt == "second" else 0.25,
                            "candidate_metrics": {"graded": 4, "total": 4},
                            "inference_cost_usd": {"candidate": None}}}
        self.assertEqual(allocated, [("first", "explore_parent"), ("second", "explore_parent"),
                                     ("second", "refine_parent")])


class GlobalValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_graph_reuses_measured_pairs_and_keeps_incumbent_on_tie(self):
        class Client(RoleFixture):
            default_parameters = cfg("base")
            role_parameters = {}

            async def validation_call(self, role, payload, profile, *, forms=None):
                profiles_used.append((role, profile["model"]))
                return await self(role, payload)

        project = {**example(), "research_features": "baseline"}
        manifest = resolve_layers({"rsi_model_search": ["base", "challenger"], "optimization_layers": {
            "optimas": {"validation_project": project, "max_trials_per_role": 1, "calls_per_trial": 64}}})
        local = {"trials": {"R7": [arm("base", [0, 1]), arm("challenger", [1, 1])]},
                 "role_parameters": {"R7": cfg("challenger")}}
        incumbent = {"R7": cfg("base")}
        states, profiles_used = [], []
        client = Client()
        result = await validate_role_changes(manifest, local, incumbent, client, states.append, {})
        self.assertEqual(result["alignment"]["roles"]["R7"]["comparisons"][0]["basis"], "no_quality_gain")
        self.assertEqual(result["role_parameters"], incumbent)
        self.assertEqual(len(states[-1]), 2)
        self.assertIn(("R7", "challenger"), profiles_used)
        self.assertTrue(all(profile == "base" for role, profile in profiles_used if role != "R7"))
        for run in result["global_validation"]["runs"]:
            self.assertEqual(run["result"]["scores"], {"held-out": 1})
        profiles_used.clear()
        again = await validate_role_changes(manifest, local, incumbent, client, states.append, states[-1])
        self.assertEqual(again, result)
        self.assertFalse(profiles_used)

    async def test_a_trial_a_failed_request_voided_is_reported_but_not_kept_for_resume(self):
        class Client(RoleFixture):
            default_parameters = cfg("base")
            role_parameters = {}
            remaining = 1000
            fail = True

            async def validation_call(self, role, payload, profile, *, forms=None):
                if self.fail:
                    self.fail = False
                    raise RuntimeError("Azure HTTP 500")
                return await self(role, payload)

        project = {**example(), "research_features": "baseline"}
        manifest = resolve_layers({"rsi_model_search": ["base", "challenger"], "optimization_layers": {
            "optimas": {"validation_project": project, "max_trials_per_role": 1, "calls_per_trial": 64}}})
        local = {"trials": {"R7": [arm("base", [0, 1]), arm("challenger", [1, 1])]},
                 "role_parameters": {"R7": cfg("challenger")}}
        states = []
        result = await validate_role_changes(manifest, local, {"R7": cfg("base")}, Client(), states.append, {})
        [run] = result["global_validation"]["runs"]
        self.assertEqual((run["result"]["valid"], run["result"]["request_failed"]), (False, True))
        self.assertEqual(result["alignment"]["roles"]["R7"]["comparisons"], [])
        self.assertEqual(states, [])

