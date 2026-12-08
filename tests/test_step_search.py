"""Screening instruction variants of one step with its local reward before any full run."""
import unittest
from copy import deepcopy

from rsi.step_reward import step_reward_config, step_search_candidate
from rsi.workflow import comparison, digest, evaluate
from .test_step_reward import NO_REPEATS

PLAN = {"steps": [{"id": "pick", "op": "select", "sources": ["input"], "arg": "text"},
                  {"id": "draft", "op": "llm", "sources": ["pick"], "arg": "copy"},
                  {"id": "end", "op": "strip", "sources": ["draft"], "arg": ""}]}
CASES = [{"id": "a", "input": {"text": "a--b.."}, "expected": "a-b."},
         {"id": "b", "input": {"text": "c-d."}, "expected": "c-d."}]
SPEC = {"metric": "exact", "guide": "Collapse repeated dots and dashes."}
MANIFEST = {"final": [{"id": "f", "input": {"text": "e--"}, "expected": "e-"}]}
BEHAVIOUR = {"copy": lambda t: t, "collapse": lambda t: t.replace("--", "-").replace("..", "."),
             "upper": lambda t: t.upper(), "strip marks": lambda t: t.replace("-", "").replace(".", "")}


class Model:
    remaining = 200

    def __init__(self, variants):
        self.variants, self.calls = variants, []

    async def __call__(self, role, payload):
        self.calls.append((role, deepcopy(payload)))
        if role == "TASK":
            return {"output": BEHAVIOUR[payload["instruction"]](payload["sources"]["pick"])}
        assert role == "R7" and payload["mode"] == "step_variants"
        return {"variants": [{"arg": text, "reason": "a different mechanism"} for text in self.variants], "reason": "r"}


class StepSearchTest(unittest.IsolatedAsyncioTestCase):
    async def checkpoint(self, **updates):
        runs = await evaluate(Model([]), SPEC, PLAN, CASES)
        finding = {"id": "i1", "claim": "Repeated marks remain", "need": "format", "step": "draft",
                   "validity": {"status": "confirmed"}}
        return {"spec": SPEC, "pipeline": PLAN, "runs": runs, "candidates": {}, "rounds": [],
                "cases": [{"case_id": "a", "items": [finding]}, {"case_id": "b", "items": []}],
                "step_rewards": {"draft": {"source": NO_REPEATS, "property": "No repeated mark remains", "pairs": 3}},
                **updates}

    async def search(self, model, cp, manifest=MANIFEST):
        return await step_search_candidate(model, cp, manifest, CASES, evaluate, digest, comparison)

    async def test_only_the_locally_best_variant_is_run_end_to_end(self):
        model = Model(["upper", "collapse", "copy", "collapse"])
        cp = await self.checkpoint()
        report, arms, rewards = await self.search(model, cp)
        self.assertEqual((report["status"], report["step"], report["outcome"]), ("compared", "draft", "eligible"))
        self.assertEqual(report["current_local_mean"], 0.5)
        self.assertEqual([(t["arg"], t["local_mean"], t["outcome"]) for t in report["variants"]],
                         [("upper", 0.5, "screened_out"), ("collapse", 1.0, "eligible")])
        arm, = arms.values()
        self.assertEqual(arm["pipeline"]["steps"][1]["arg"], "collapse")
        self.assertEqual({k: r["output"] for k, r in arm["runs"].items()}, {"a": "a-b.", "b": "c-d."})
        self.assertEqual(rewards, cp["step_rewards"])
        request = next(p for role, p in model.calls if role == "R7")
        self.assertEqual((request["step"]["id"], request["max_variants"], request["reward_property"]),
                         ("draft", 3, "No repeated mark remains"))
        self.assertEqual(request["findings"], [{"claim": "Repeated marks remain", "need": "format"}])
        self.assertNotIn("expected", str(request))
        tasks = [p for role, p in model.calls if role == "TASK"]
        # Two variants ran on the step alone (2 cases each, earlier steps reused); one variant ran in full.
        self.assertEqual((report["local_runs"], len(tasks)), (4, 6))
        self.assertTrue(all(set(p["sources"]) == {"pick"} for p in tasks))
        self.assertEqual(sum(p["instruction"] == "upper" for p in tasks), 2)

    async def test_a_full_run_that_contradicts_the_reward_drops_it(self):
        model = Model(["strip marks"])
        report, arms, rewards = await self.search(model, await self.checkpoint())
        self.assertEqual((report["status"], report["outcome"], report["mean_gain"]), ("compared", "not_eligible", -0.5))
        self.assertTrue(report["reward_dropped"])
        self.assertEqual((rewards, len(arms)), ({}, 1))

    async def test_variants_that_do_not_beat_the_current_step_never_reach_a_full_run(self):
        model = Model(["upper", "copy"])
        report, arms, _ = await self.search(model, await self.checkpoint())
        self.assertEqual((report["status"], arms), ("screened_out", {}))
        self.assertEqual(len([1 for role, _ in model.calls if role == "TASK"]), 2)
        declined, arms, _ = await self.search(Model(["copy"]), await self.checkpoint())
        self.assertEqual((declined["status"], arms), ("declined", {}))

    async def test_search_waits_for_a_reward_a_shortfall_and_a_stagnant_round(self):
        eligible = {"x": {"comparison": {"eligible": True}}}
        solved = {key: {**run, "grade": {**run["grade"], "score": 1, "violations": [], "readiness": "ready"}}
                  for key, run in (await self.checkpoint())["runs"].items()}
        blind = {"draft": {"source": "def run(sources, output):\n    return 1.0", "property": "p", "pairs": 2}}
        cases = {
            "no reward": ({"step_rewards": {}}, MANIFEST, "skipped", "accepted local reward"),
            "selectable candidate": ({"candidates": eligible}, MANIFEST, "skipped", "selectable candidate"),
            "all ready": ({"runs": solved}, MANIFEST, "skipped", "short of ready"),
            "no shortfall": ({"step_rewards": blind}, MANIFEST, "skipped", "no shortfall"),
            "held": ({"held_scopes": ["s"]}, MANIFEST, "skipped", "held rubric"),
            "hints only": ({}, {**MANIFEST, "step_rewards": {"search": False}}, "disabled", None),
            "off": ({}, {**MANIFEST, "step_rewards": False}, "disabled", None),
        }
        for name, (updates, manifest, status, reason) in cases.items():
            with self.subTest(name=name):
                model = Model(["collapse"])
                report, arms, _ = await self.search(model, await self.checkpoint(**updates), manifest)
                self.assertEqual((report["status"], arms, model.calls), (status, {}, []))
                if reason:
                    self.assertIn(reason, report["reason"])
        forced = {**MANIFEST, "step_rewards": {"always": True, "variants": 2}}
        report, arms, _ = await self.search(Model(["collapse"]), await self.checkpoint(candidates=eligible), forced)
        self.assertEqual((report["status"], len(arms)), ("compared", 1))
        self.assertEqual(step_reward_config({}), {"max_steps": 2, "search": True, "variants": 3, "always": False})
        for bad in ({"variants": 1}, {"variants": 5}, {"search": 1}, {"always": "yes"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                step_reward_config({"step_rewards": bad})


if __name__ == "__main__":
    unittest.main()
