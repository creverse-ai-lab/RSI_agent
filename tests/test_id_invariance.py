"""A proposed policy edit must decide the same way when the opaque IDs of its recorded inputs are renamed.

Both refused edits below pass the contract inputs and change a cited decision, so before this check they were
benchmarked and adopted although they only recognise the IDs of the run they were proposed on.
"""
import unittest
from copy import deepcopy
from unittest import mock

from rsi.composition import COMPOSITION_POLICY
from rsi.policy_memory import load_policy_memory
from rsi.v2 import CONTRACT_INPUTS, MODULES, _check_relabelled, _relabel, _repairs, replay_v2
from rsi.sandbox import CodeStepError
from tests import test_policy_memory as memory_tests
from tests.test_policy_memory import PLAN_BENCH, PLAN_TARGET
from tests.test_v2_modules import (BENCH, JOINT, LATEST, MARKS, ORDER_BENCH, ORDER_USER, REVERSED, USER, Marks, Orders,
                                   project, proposals, propose, run)

# Reverses exactly the plans of the recorded case, and nothing else.
FIRST_TWO = ('def run(plans):\n    ids = [plan["id"] for plan in plans]\n'
             '    return ids[::-1] if ids == ["i1", "i2"] else ids\n')
# Joint for three repairs, as on the optimized task, and on the benchmark only when its third case is offered.
BY_COUNT = COMPOSITION_POLICY.replace('"separate"', '"joint" if len(repairs) > 2 or any(r["id"] == "r1c3" for r in repairs) else "separate"')
# Asks for the joint audit only when the recorded first repair is offered.
NAMED_JOINT = COMPOSITION_POLICY.replace('"separate"', '"joint" if any(r["id"] == "r1c1" for r in repairs) else "separate"')
SUFFIX_JOINT = NAMED_JOINT.replace('r["id"] == "r1c1"', 'r["id"].endswith("1")')
STAGES = ("edit", "static", "contract", "replay")


def incidents(module):
    return [{"id": f"contract{n}", "offered": offered} for n, offered in enumerate(CONTRACT_INPUTS[module])]


class RenamingTest(unittest.TestCase):
    def test_ids_and_links_are_renamed_in_order_on_a_copy(self):
        offered = _repairs((1, 5, 1, 1, (1,)), (1, 8, 1, 2, (0,)), (2, 10, 0.5, 3, ()), carried=(2,))
        kept = deepcopy(offered)
        rows, back = _relabel("composition", offered)
        self.assertEqual(offered, kept)
        first, second, carried = (row["id"] for row in rows)
        self.assertTrue(first.startswith("r1c") and second.startswith("r1c") and carried.startswith("p1r2c"))
        self.assertEqual([row["conflicts_with"] for row in rows], [[second], [first], []])
        self.assertEqual([{k: v for k, v in row.items() if k not in ("id", "conflicts_with")} for row in rows],
                         [{k: v for k, v in row.items() if k not in ("id", "conflicts_with")} for row in offered])
        self.assertEqual(back, {first: "r1c5", second: "r1c8", carried: "p1r2c10"})
        for module, inputs in CONTRACT_INPUTS.items():
            for offered in inputs:
                rows, back = _relabel(module, offered)
                old, new = [row["id"] for row in offered], [row["id"] for row in rows]
                with self.subTest(module=module, size=len(old)):
                    self.assertFalse(set(old) & set(new))
                    self.assertEqual([back[key] for key in new], old)
                    self.assertEqual(sorted(new, key=lambda key: back[key]), sorted(new))
                    if module != "selection":
                        self.assertTrue(all(key[-1] != back[key][-1] for key in new))
                        def number(key):
                            return int(key[1:] if module == "planning" else key.split("c")[-1])
                        self.assertEqual(sorted(new, key=lambda key: number(back[key])), sorted(new, key=number))
                    for field in ("after", "conflicts_with"):
                        self.assertEqual([[back[key] for key in row.get(field, [])] for row in rows],
                                         [row.get(field, []) for row in offered])


class InvarianceTest(unittest.IsolatedAsyncioTestCase):
    async def test_generic_code_and_its_tie_breaks_pass(self):
        sources = {
            "composition": [COMPOSITION_POLICY, JOINT,
                            'def run(repairs):\n    return {"repairs": sorted(r["id"] for r in repairs), "audit": "joint"}\n',
                            # Carried repairs first, read from the ID prefix the rename keeps.
                            'def run(repairs):\n    order = sorted(repairs, key=lambda r: (not r["id"].startswith("p"), r["round"]))\n'
                            '    return {"repairs": [r["id"] for r in order], "audit": "separate"}\n'],
            "planning": [MODULES["planning"][0], LATEST, REVERSED.replace("[::-1]", "")],
            # Ties broken by the largest ID, the smallest ID and the first row.
            "selection": [MODULES["selection"][0], 'def run(c):\n    return min(r["id"] for r in c)\n',
                          'def run(c):\n    return c[0]["id"]\n']}
        for module, codes in sources.items():
            for source in codes:
                with self.subTest(module=module, source=source):
                    await _check_relabelled(module, source, incidents(module))

    async def test_valid_answers_that_name_recorded_ids_are_refused(self):
        chosen = sorted(row["id"] for row in CONTRACT_INPUTS["selection"][1])[0]
        sources = {"composition": NAMED_JOINT.replace("r1c1", "r1c5"),
                   "planning": FIRST_TWO.replace('["i1", "i2"]', '["i4", "i9"]'),
                   # Picks one of three equal candidates by its recorded name, not by its place in the order.
                   "selection": f'def run(c):\n    return "{chosen}" if any(r["id"] == "{chosen}" for r in c) else c[-1]["id"]\n'}
        for module, source in sources.items():
            with self.subTest(module):
                # Every answer is valid on the recorded input itself.
                for offered in CONTRACT_INPUTS[module]:
                    await MODULES[module][1](source, offered)
                with self.assertRaisesRegex(CodeStepError, "changed when its IDs were renamed"):
                    await _check_relabelled(module, source, incidents(module))


class ProposalTest(unittest.IsolatedAsyncioTestCase):
    async def test_id_bound_edits_are_refused_before_any_benchmark(self):
        for world, module, after, manifest, bench in ((Orders, "planning", FIRST_TWO, ORDER_USER, ORDER_BENCH),
                                                      (Marks, "composition", NAMED_JOINT, USER, BENCH),
                                                      (Marks, "composition", SUFFIX_JOINT, USER, BENCH)):
            with self.subTest(module):
                record, call, arms = await run(world, propose(module, after), manifest, [bench])
                [change] = record["checkpoint"]["v2"]["changes"]
                self.assertEqual((change["status"], change["outcome"]), ("rejected", "invalid_proposal"))
                self.assertIn("changed when its IDs were renamed", change["reason"])
                self.assertEqual((arms, len(proposals(call))), ([], 1))
                self.assertEqual(change["verification"], [{"stage": stage, "status": "failed" if stage == "replay" else "passed"}
                                                          for stage in STAGES])
                self.assertTrue(any(row["changed"] and row["cited"] for row in change["replay"]))
                # Without the check, the same edit reaches the benchmark and is adopted.
                with mock.patch("rsi.v2._check_relabelled", mock.AsyncMock()):
                    record, _, arms = await run(world, propose(module, after), manifest, [bench])
                self.assertEqual(record["checkpoint"]["v2"]["changes"][0]["status"], "adopted")
                self.assertTrue(arms)


class Quiet(Marks):
    """Finds nothing in a case without a doubled mark."""

    async def __call__(self, role, p):
        if role == "R3" and p.get("mode") == "details" and not any(m * 2 in p["actual"]["output"] for m in MARKS.values()):
            return {"items": []}
        return await super().__call__(role, p)


class BenchmarkTest(unittest.IsolatedAsyncioTestCase):
    async def test_an_edit_that_reads_the_ids_of_a_benchmark_decision_is_refused(self):
        bench = project("meta-ids", ["e--", "f", "g.."], ["h--.."])
        record, _, arms = await run(Quiet, propose("composition", BY_COUNT), USER, [bench])
        [change] = record["checkpoint"]["v2"]["changes"]
        # The three repairs of the optimized task pass the check; the two of the benchmark, r1c1 and r1c3, do not.
        self.assertEqual((change["status"], change["outcome"]), ("rejected", "benchmark_failed"), change["reason"])
        [row] = change["benchmark"]
        self.assertEqual((row["status"], row["decisions"]["changed"]), ("policy_failed", 1))
        self.assertIn("phase1.r1.composition changed when its IDs were renamed", row["reason"])
        self.assertEqual(record["checkpoint"]["v2"]["policies"]["composition"]["version"], 0)
        # No request is made for it: both arms asked what they ask without the check.
        with mock.patch("rsi.v2._check_relabelled", mock.AsyncMock()):
            unchecked, _, others = await run(Quiet, propose("composition", BY_COUNT), USER, [bench])
        self.assertEqual(unchecked["checkpoint"]["v2"]["changes"][0]["status"], "adopted")
        self.assertEqual(len(arms[1].calls), len(others[1].calls))
        self.assertLessEqual(len(arms[0].calls), len(others[0].calls))


class ReuseTest(unittest.IsolatedAsyncioTestCase):
    setUp, run_v2 = memory_tests.PolicyMemoryTest.setUp, memory_tests.PolicyMemoryTest.run_v2

    async def test_an_old_id_bound_edit_still_replays_but_does_not_use_the_next_proposal(self):
        # A run recorded before the check adopted the edit.
        with mock.patch("rsi.v2._check_relabelled", mock.AsyncMock()):
            source = await self.run_v2(Orders(propose("planning", FIRST_TWO)), ORDER_USER, [ORDER_BENCH])
        [old] = source["checkpoint"]["v2"]["changes"]
        self.assertEqual(old["status"], "adopted")
        [replayed] = await replay_v2(source["checkpoint"])
        self.assertEqual(replayed["result"], "changed")
        memory = await load_policy_memory(self.store, [source["id"]], PLAN_TARGET, [PLAN_BENCH])
        self.assertEqual([edit["use"] for edit in memory["edits"]], ["reusable"])
        # The old edit would consume the only proposal if offered. The model can still supply a general solution.
        call = Orders(propose("planning", LATEST))
        target = await self.run_v2(call, PLAN_TARGET, [PLAN_BENCH], sources=[source["id"]])
        [change] = target["checkpoint"]["v2"]["changes"]
        [request] = proposals(call)
        self.assertNotIn("transfer", request)
        [entry] = change["transfer"]
        self.assertEqual((entry["use"], entry["reason"]), ("excluded", "renaming_failed"))
        self.assertEqual((change["status"], change["after_source"]), ("adopted", LATEST))


if __name__ == "__main__":
    unittest.main()
