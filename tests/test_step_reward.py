"""Local step rewards fitted to final grades: pair mining, acceptance, and the router's view."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from rsi.step_reward import agreement, learn_step_rewards, preference_pairs, score_traces, step_reward_config
from rsi.store import Store
from rsi.workflow import build_graph, validate_manifest
from .test_sequential_repairs import PunctuationRoles

NO_REPEATS = '''import re

def run(sources, output):
    if not isinstance(output, str):
        return 0
    return 0.0 if re.search(r"--|\\.\\.", output) else 1.0
'''
MEMORIZED = 'def run(sources, output):\n    return 1.0 if output == "a-b." else 0.0\n'
DRAFT = {"id": "draft", "op": "llm", "arg": "copy", "sources": ["input"]}
END = {"id": "end", "op": "strip", "sources": ["draft"], "arg": ""}


def run(text, output, score, *, tail=True):
    trace = [{"id": "draft", "op": "llm", "inputs": {"input": text}, "output": output}]
    if tail:
        trace.append({"id": "end", "op": "strip", "inputs": {"draft": output}, "output": output})
    return {"output": output, "trace": trace, "grade": {"score": score}}


def checkpoint(cases, extra_arms=()):
    """The initial pipeline copies; the selected one collapses repeats at the same step."""
    plan = {"steps": [DRAFT, END]}
    fixed = {"steps": [{**DRAFT, "arg": "both"}, END]}
    initial = {key: run(text, text, 0) for key, (text, _) in cases.items()}
    solved = {key: run(text, good, 1) for key, (text, good) in cases.items()}
    arms = {"fixed": {"pipeline": fixed, "runs": solved}, **dict(extra_arms)}
    return {"initial": plan, "initial_dev": initial, "pipeline": fixed, "runs": solved,
            "rounds": [{"round": 1, "candidates": arms}], "spec": {"guide": "Collapse repeated dots and dashes."}}


CASES = {"a": ("a--b..", "a-b."), "b": ("c..d", "c.d"), "c": ("e--", "e-")}


class Reviewer:
    remaining = 100

    def __init__(self, reply):
        self.reply = reply
        self.payloads = []

    async def __call__(self, role, payload):
        assert role == "STEP_REWARD"
        self.payloads.append(deepcopy(payload))
        return self.reply


class PairTest(unittest.TestCase):
    def test_pairs_need_same_inputs_different_outputs_and_an_unchanged_tail(self):
        other_tail = {"steps": [{**DRAFT, "arg": "both"}, {**END, "op": "expr", "arg": "@"}]}
        same_score = {"steps": [{**DRAFT, "arg": "dots"}, END]}
        cp = checkpoint(CASES, {
            "tail": {"pipeline": other_tail, "runs": {"a": run("a--b..", "a-b..", 1)}},
            "tied": {"pipeline": same_score, "runs": {"a": run("a--b..", "a--b.", 0)}},
            "failed": {"pipeline": same_score, "runs": {"b": {"execution_error": "x", "trace": [], "grade": {"score": 0}}}},
        })
        pairs = preference_pairs(cp)
        self.assertEqual(set(pairs), {"draft"})
        by_case = {}
        for pair in pairs["draft"]:
            by_case.setdefault(pair["case_id"], []).append((pair["better"], pair["worse"]))
        # Case a: the solved output beats both lower-scored outputs; the changed-tail trial is not comparable.
        self.assertEqual(sorted(by_case["a"]), [("a-b.", "a--b."), ("a-b.", "a--b..")])
        self.assertEqual((by_case["b"], by_case["c"]), ([("c.d", "c..d")], [("e-", "e--")]))
        self.assertTrue(all(pair["sources"] == {"input": text} for pair, text in
                            zip(pairs["draft"][-1:], ["e--"])))


class LearnTest(unittest.IsolatedAsyncioTestCase):
    async def test_aligned_reward_is_accepted_on_fit_and_holdout_and_scores_a_trace(self):
        call = Reviewer({"reward": NO_REPEATS, "property": "No repeated mark remains", "reason": "guide"})
        cp = checkpoint(CASES)
        rewards, report = await learn_step_rewards(call, cp, {})
        entry = report["steps"]["draft"]
        self.assertEqual((report["status"], entry["outcome"], entry["pairs"]), ("fitted", "accepted", 3))
        self.assertEqual((entry["fit_agreement"], entry["holdout_agreement"]), (1.0, 1.0))
        payload, = call.payloads
        self.assertEqual(len(payload["pairs"]), 2)  # one pair is withheld to check the function
        self.assertEqual(payload["step"], {"id": "draft", "op": "llm", "arg": "both"})
        self.assertEqual(set(payload["pairs"][0]), {"sources", "better", "worse"})
        self.assertEqual(rewards["draft"]["holdout_pairs"], 1)
        scores = await score_traces(rewards, {"bad": run("z--", "z--", 0), "good": run("z--", "z-", 1), "none": {}})
        self.assertEqual(scores["bad"], {"draft": {"score": 0.0, "pairs": 3, "property": "No repeated mark remains"}})
        self.assertEqual((scores["good"]["draft"]["score"], scores["none"]), (1.0, {}))
        # A reward that still ranks every pair is kept without another model call.
        kept, again = await learn_step_rewards(call, {**cp, "step_rewards": rewards}, {})
        self.assertEqual((again["steps"]["draft"]["outcome"], len(call.payloads), kept), ("kept", 1, rewards))

    async def test_memorized_declined_invalid_and_disabled_rewards_are_not_used(self):
        cp = checkpoint(CASES)
        outcomes = {
            MEMORIZED: "rejected_misaligned",
            "def run(sources, output):\n    return 5": "rejected_misaligned",
            "import os\ndef run(sources, output):\n    return 1": "error",
            "def run(output):\n    return 1": "error",
            None: "declined",
        }
        for source, outcome in outcomes.items():
            with self.subTest(source=source):
                call = Reviewer({"reward": source, "property": "p", "reason": "r"})
                rewards, report = await learn_step_rewards(call, checkpoint(CASES), {})
                self.assertEqual((report["steps"]["draft"]["outcome"], rewards), (outcome, {}))
        shown_then_withheld = checkpoint({"a": CASES["a"], "c": CASES["c"]})
        _, report = await learn_step_rewards(Reviewer({"reward": MEMORIZED}), shown_then_withheld, {})
        entry = report["steps"]["draft"]
        self.assertEqual((entry["fit_agreement"], entry["holdout_agreement"], entry["outcome"]),
                         (1.0, 0.0, "rejected_misaligned"))
        call = Reviewer({"reward": NO_REPEATS})
        self.assertEqual(await learn_step_rewards(call, cp, {"step_rewards": False}), ({}, {"status": "disabled"}))
        few = checkpoint({"a": CASES["a"]})
        self.assertEqual((await learn_step_rewards(call, few, {}))[1], {"status": "no_pairs", "steps": {}})
        self.assertEqual(call.payloads, [])
        self.assertEqual(await agreement(NO_REPEATS, [{"sources": {}, "better": "a-", "worse": "a--"}]), 1.0)
        for bad in ("on", {"max_steps": 0}, {"max_steps": 7}, {"n": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                step_reward_config({"step_rewards": bad})


class RewardGraphTest(unittest.IsolatedAsyncioTestCase):
    async def test_second_round_router_sees_scores_from_a_reward_fitted_on_round_one(self):
        class Roles(PunctuationRoles):
            async def __call__(self, role, payload):
                if role == "STEP_REWARD":
                    self.calls.append((role, deepcopy(payload)))
                    return {"reward": NO_REPEATS, "property": "No repeated mark remains", "reason": "guide"}
                return await super().__call__(role, payload)

        manifest = {"project": "punctuation", "guide": "Collapse repeated dots and dashes.", "metric": "exact",
                    "research_features": "baseline", "pipeline": {"steps": [DRAFT]},
                    "design": [{"id": "example", "input": "x--", "expected": "x-"}],
                    "dev": [{"id": "one", "input": "a--b..", "expected": "a-b."},
                            {"id": "two", "input": "c--d..", "expected": "c-d."},
                            # No repair in this fixture reaches this answer, so a second round still runs.
                            {"id": "three", "input": "e!", "expected": "E!"}],
                    "final": [{"id": "held-out", "input": "e..f--", "expected": "e.f-"}],
                    "case_slots_per_round": 2, "few_shot": False, "redesign": False}
        validate_manifest(manifest)
        model = Roles()
        with tempfile.TemporaryDirectory() as directory, Store(Path(directory, "db")) as store:
            record = store.begin("punctuation", manifest, {})
            await build_graph(model, manifest, store, record["id"], None, 2).ainvoke({"checkpoint": {}})
            cp = store.get(record["id"])["checkpoint"]
        first, second = cp["rounds"]
        self.assertEqual(first["step_rewards"], {"status": "no_pairs", "steps": {}})
        self.assertEqual(second["step_rewards"]["steps"]["draft"]["outcome"], "accepted")
        self.assertEqual(cp["step_rewards"]["draft"]["property"], "No repeated mark remains")
        routed = [p for role, p in model.calls if role == "R6" and "mode" not in p]
        self.assertTrue(all("step_rewards" not in p for p in routed[:2]))
        self.assertEqual([p["step_rewards"]["draft"]["score"] for p in routed[2:]], [1.0, 1.0])
        fitted = [p for role, p in model.calls if role == "STEP_REWARD"]
        self.assertEqual(len(fitted), 1)
        self.assertNotIn("expected", str(fitted))


if __name__ == "__main__":
    unittest.main()
