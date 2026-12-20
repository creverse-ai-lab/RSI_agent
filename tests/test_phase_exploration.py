"""v2 phase boundaries that change nothing keep the case turns of the phases before them.

With one case slot, a phase that only restarted its round count used to diagnose the same first case again.
"""
import unittest

from rsi.workflow import digest, exploration_queue, stagnant_rounds
from tests.test_v2_modules import BENCH, Marks, project, proposals, run


class Blind(Marks):
    """The overview of every case in `blind` finds nothing, although its mark is doubled like the others."""
    blind = ("a--",)

    def __init__(self, reply=None):
        super().__init__(reply)
        self.overviews = []

    async def __call__(self, role, p):
        if role == "R3" and p.get("mode") == "overview":
            self.overviews.append(p["case"]["input"]["text"])
            if p["case"]["input"]["text"] in self.blind:
                return {"lenses": []}
        return await super().__call__(role, p)


class AllBlind(Blind):
    blind = ("a--", "b--")


def abstain(p):
    return {"module": None, "reason": "no clear cause"}


def single_slot(dev):
    # Two development cases with the same doubled mark; the repair of either one fixes every final case.
    return {**project("slots", dev, ["c--", "d--", "e"]), "case_slots_per_round": 1}


def scheduled(record):
    cp = record["checkpoint"]
    rounds = [rd for phase in cp["v2"]["phases"] for rd in phase.get("round_log", [])] + cp["rounds"]
    return [[case["case_id"] for case in rd["cases"] if case["route"] != "unscheduled"] for rd in rounds]


class PhaseTurnsTest(unittest.IsolatedAsyncioTestCase):
    async def test_the_next_phase_diagnoses_the_unseen_case_in_either_order(self):
        for dev, turns in ((["a--", "b--"], [["dev-0"], ["dev-1"]]), (["b--", "a--"], [["dev-0"]])):
            with self.subTest(dev=dev):
                record, call, _ = await run(Blind, abstain, single_slot(dev), [], phases=3)
                cp = record["checkpoint"]
                self.assertEqual(scheduled(record), turns)
                self.assertEqual([phase["stop"] for phase in cp["v2"]["phases"]][-1], "goal_reached")
                self.assertEqual({key: run["output"] for key, run in cp["final"]["working"].items()},
                                 {"final-0": "c-", "final-1": "d-", "final-2": "e"})
                # One overview per round: the earlier turn changes the order, not the number of cases.
                self.assertEqual(len(call.overviews), len(turns))

    async def test_a_boundary_without_a_policy_change_keeps_the_turns(self):
        # Layer 2 runs with a benchmark but finds no testable decision, so no module changes.
        record, call, arms = await run(Blind, abstain, single_slot(["a--", "b--"]), [BENCH], phases=2)
        self.assertEqual(record["checkpoint"]["v2"]["changes"][0]["outcome"], "no_evidence")
        self.assertEqual((scheduled(record), arms, len(proposals(call))), ([["dev-0"], ["dev-1"]], [], 0))

    async def test_a_solved_case_cannot_displace_a_second_try_at_the_only_failure(self):
        class MissOnce(Blind):
            async def __call__(self, role, p):
                if self.overviews:
                    self.blind = ()
                return await super().__call__(role, p)

        for dev in (["a--", "ok"], ["ok", "a--"]):
            with self.subTest(dev=dev):
                record, call, _ = await run(MissOnce, abstain, single_slot(dev), [], phases=2)
                self.assertEqual(call.overviews, ["a--", "a--"])
                self.assertEqual(record["checkpoint"]["v2"]["phases"][-1]["stop"], "goal_reached")

    async def test_the_first_phase_retries_the_only_failure_before_a_solved_case(self):
        class MissOnce(Blind):
            async def __call__(self, role, p):
                if self.overviews:
                    self.blind = ()
                return await super().__call__(role, p)

        for dev, rounds in ((["a--", "ok"], 2), (["a--", "ok"], 5), (["ok", "a--"], 2)):
            with self.subTest(dev=dev, rounds=rounds):
                record, call, _ = await run(MissOnce, abstain, single_slot(dev), [], phases=1, rounds=rounds)
                self.assertEqual(call.overviews, ["a--", "a--"])
                self.assertEqual(record["checkpoint"]["v2"]["phases"][-1]["stop"], "goal_reached")

    async def test_a_perfect_exact_baseline_skips_the_rounds(self):
        record, call, _ = await run(Marks, abstain, project("perfect", [f"ok{n}" for n in range(10)], ["e"]), [], phases=2)
        cp = record["checkpoint"]
        # No design case: R2 has nothing to ground a preference in, so it is not asked.
        self.assertEqual([role for role, _ in call.calls], ["R1"])
        self.assertEqual(([phase["stop"] for phase in cp["v2"]["phases"]], cp["rounds"]), (["goal_reached"], []))
        self.assertEqual((cp["final"]["status"], cp["release_blocked"]), ("complete", False))

    async def test_unrepairable_cases_still_end_the_run_without_extra_turns(self):
        record, call, _ = await run(AllBlind, abstain, single_slot(["a--", "b--"]), [], phases=3)
        cp = record["checkpoint"]
        self.assertEqual(scheduled(record), [["dev-0"], ["dev-1"], ["dev-0"]])
        self.assertEqual([phase["stop"] for phase in cp["v2"]["phases"]], ["round_limit"] * 3)
        self.assertEqual(cp["final"]["working"]["final-0"]["output"], "c--")
        self.assertEqual(call.overviews, ["a--", "b--", "a--"])

    async def test_perfect_final_cannot_excuse_an_unresolved_development_case(self):
        task = {**project("unresolved", ["a--", "b.."], ["c..", "d..", "e"]), "case_slots_per_round": 1}
        record, _, _ = await run(Blind, abstain, task, [], phases=2)
        cp = record["checkpoint"]
        self.assertEqual(scheduled(record), [["dev-0"], ["dev-1"]])
        self.assertEqual([row["grade"]["score"] for row in cp["final"]["working"].values()], [1, 1, 1])
        self.assertTrue(cp["release_blocked"])
        self.assertIn("dev/dev-0: edit", cp["final"]["release_reasons"])


class QueueTest(unittest.TestCase):
    def test_v2_puts_every_failure_before_a_ready_case_and_v1_keeps_the_turn_order(self):
        grade = lambda score: {"grade": {"score": score, "violations": []}}
        dev = [{"id": key} for key in ("tried", "fresh", "ok")]
        cp = {"runs": {"tried": grade(0), "fresh": grade(0), "ok": grade(1)},
              "rounds": [{"cases": [{"case_id": "tried", "route": "keep"}]}]}
        order = lambda **options: [case["id"] for case in exploration_queue(dev, cp, 3, **options)]
        self.assertEqual(order(), ["fresh", "ok", "tried"])
        # Among failures the case with fewer turns still goes first.
        self.assertEqual(order(failures_first=True), ["fresh", "tried", "ok"])


def round_row(pipeline, **fields):
    return {"exploration_baseline": digest(pipeline), "selected": digest(pipeline), "improved": False,
            "rubric_version": 1, "cases": [], **fields}


class StagnantRoundsTest(unittest.TestCase):
    pipeline, other = {"steps": [1]}, {"steps": [2]}

    def checkpoint(self, phases, rounds=(), versions=None, rubric=1):
        versions = versions or {"selection": 0}
        return {"pipeline": self.pipeline, "spec": {"rubric_version": rubric}, "rounds": list(rounds),
                "v2": {"policies": {name: {"version": number} for name, number in versions.items()},
                       "phases": [{"phase": n, "policy_versions": phase_versions, "round_log": log}
                                  for n, (phase_versions, log) in enumerate(phases, 1)]}}

    def test_only_unchanged_contiguous_rounds_count(self):
        same, kept = round_row(self.pipeline), round_row(self.pipeline, selected=None)
        before = round_row(self.other, selected=digest(self.pipeline), improved=True)
        cases = {
            "unchanged phases": ([({"selection": 0}, [same]), ({"selection": 0}, [kept])], {}, [kept, same]),
            "v1 checkpoint": ([], {}, []),
            "after an improvement": ([({"selection": 0}, [before, same])], {}, [same]),
            "after an adoption": ([({"selection": 0}, [same]), ({"selection": 1}, [same])], {"versions": {"selection": 1}},
                                  [same]),
            "other policy version": ([({"selection": 1}, [same])], {}, []),
            "unrecorded versions": ([(None, [same])], {}, []),
            "revised rubric": ([({"selection": 0}, [same])], {"rubric": 2}, []),
            "this phase moved on": ([({"selection": 0}, [same])], {"rounds": [before]}, []),
            "earlier pipeline": ([({"selection": 0}, [round_row(self.other)])], {}, []),
        }
        for name, (phases, options, expected) in cases.items():
            with self.subTest(name):
                cp = self.checkpoint(phases, **options)
                if not phases:
                    cp.pop("v2")
                self.assertEqual(stagnant_rounds(cp), expected)


if __name__ == "__main__":
    unittest.main()
