"""v2 accounting: run-wide rounds, benchmark requests apart from the run's own, USD savings and shorter R8 requests."""
import asyncio
import io
import json
import os
import re
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

from rsi.history import iter_rounds, round_offset
from rsi.model import R8_REFERENCES, AzureModel
from rsi.store import Store
from rsi.usage import price_rates
from rsi.v2_cost import _actual_usage, _meta_usage, _spent, cost_saving

PARAMS = {"model": "m", "reasoning_effort": "low", "max_output_tokens": 100}
TARIFFS = {"m": {"rates": {**price_rates((10, 1, 50), "12.5"), "long_context": price_rates((20, 2, 75), "25")},
                 "long_context_above_input_tokens": 1000}}
ENV = {"AZURE_OPENAI_ENDPOINT": "https://example.org", "AZURE_OPENAI_API_KEY": "unused"}


def azure(**options):
    with mock.patch.dict(os.environ, ENV):
        return AzureModel(model="m", **options)


def answer(inputs=100, outputs=2, cached=0, writes=0):
    usage = {"input_tokens": inputs, "output_tokens": outputs,
             "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": writes}}
    return {"model": "m", "status": "completed", "usage": usage,
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}]}


def phases(*logs, stage="layer1", extra=(), **state):
    """A v2 state whose first phases are archived with these round numbers, and `extra` phases that are not."""
    rows = [{"phase": n, "round_log": [{"round": r} for r in log]} for n, log in enumerate(logs, 1)]
    return {"stage": stage, "phases": [*rows, *({"phase": n} for n in extra)], "changes": [], **state}


class HistoryTest(unittest.TestCase):
    def test_v2_rounds_are_numbered_across_phases_once_and_v1_rounds_are_untouched(self):
        old = {"rounds": [{"round": 1}, {"round": 2}]}
        self.assertEqual((round_offset(old), list(iter_rounds(old))), (0, old["rounds"]))
        # While the policy is tested the ended phase is listed, but its rounds are still only in `rounds`.
        testing = {"rounds": [{"round": 1}, {"round": 2}], "v2": phases(stage="testing_policy", extra=[1])}
        self.assertEqual([(r["round"], r["phase"], r["phase_round"]) for r in iter_rounds(testing)], [(1, 1, 1), (2, 1, 2)])
        for stage, extra in (("layer1", []), ("final", [3])):
            cp = {"rounds": [{"round": 1, "kept": "x"}], "v2": phases([1, 2], [1], stage=stage, extra=extra)}
            before = deepcopy(cp)
            rows = list(iter_rounds(cp))
            self.assertEqual(round_offset(cp), 3)
            self.assertEqual([(r["round"], r["phase"], r["phase_round"]) for r in rows],
                             [(1, 1, 1), (2, 1, 2), (3, 2, 1), (4, 3, 1)])
            self.assertEqual((rows[-1]["kept"], cp), ("x", before))


class UsageTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "runs.sqlite")
        self.cfg = {"model": "m", "model_tariffs": TARIFFS}

    def send(self, store, rid, role, meta=False, measured=True):
        ticket = (store.reserve_meta_attempt(rid, role, PARAMS) if meta else store.reserve_attempt(rid, role, 99, PARAMS))
        if measured:
            store.record_usage(rid, ticket, 100, 0, 0, 2)  # 0.0011 USD
        return ticket

    def test_each_request_belongs_to_one_stage_of_one_phase_and_survives_a_restart(self):
        with Store(self.path) as store:
            rid = store.begin("p", {}, self.cfg)["id"]
            self.assertEqual(self.send(store, rid, "R1"), 1)
            store.save(rid, {"phase": "swarm", "rounds": [], "v2": phases()})
            self.send(store, rid, "R8")
            # The graph stopped at the final stage, and the run moves on to the policy.
            store.save(rid, {"phase": "finalize", "rounds": [{"round": 1}], "v2": phases(stage="testing_policy", extra=[1])})
            self.assertEqual(self.send(store, rid, "POLICY"), 3)
            self.assertEqual([self.send(store, rid, role, meta=True) for role in ("R8", "R8", "R9")], [-1, -2, -3])
        with Store(self.path) as store:
            store.begin("p", {}, self.cfg)
            self.assertEqual((self.send(store, rid, "R8", meta=True), store.attempts(rid)), (-4, 3))
            done = {"meta_usage": {"total": {"requests": 4}}, "phase": 1}
            store.save(rid, {"phase": "swarm", "rounds": [], "v2": phases([1], changes=[done])})
            self.assertEqual(self.send(store, rid, "R8"), 4)
            store.save(rid, {"phase": "finalize", "rounds": [{"round": 1}], "v2": phases([1], stage="final", extra=[2], changes=[done])})
            self.send(store, rid, "R9")
            report = store.usage_report(store.get(rid))
            self.assertEqual(store.requests_by_role(rid), {"R1": 1, "R8": 2, "POLICY": 1, "R9": 1})
        self.assertEqual([(r["round"], r["phase"], r["phase_round"], r["usage"]["attempts"]) for r in report["rounds"]],
                         [(1, 1, 1, 1), (2, 2, 1, 1)])
        self.assertEqual([(r["phase"], r["usage"]["attempts"]) for r in report["policy"]], [(1, 1)])
        self.assertEqual([(r["phase"], r["usage"]["attempts"]) for r in report["meta"]["by_phase"]], [(1, 4)])
        self.assertEqual(set(report["final"]["by_role"]), {"R9"})
        self.assertEqual([report[k]["attempts"] for k in ("setup", "total", "meta", "all")], [1, 5, 4, 9])
        self.assertEqual({role: row["attempts"] for role, row in report["all"]["by_role"].items()},
                         {"R1": 1, "R8": 5, "R9": 2, "POLICY": 1})
        self.assertEqual((report["meta"]["complete"], report["all"]["complete"]), (True, True))
        self.assertAlmostEqual(report["total"]["estimated_cost_usd"], 5 * .0011)
        self.assertAlmostEqual(report["all"]["estimated_cost_usd"], 9 * .0011)

    async def test_fresh_benchmark_clients_log_parallel_and_failed_requests(self):
        failed = [HTTPError("x", 500, "", {}, io.BytesIO(b"{}"))]
        guard = threading.Lock()

        def post(*_):
            with guard:
                if failed:
                    raise failed.pop()
            return answer()
        with Store(self.path) as store:
            rid = store.begin("p", {}, self.cfg)["id"]
            store.save(rid, {"phase": "finalize", "rounds": [{"round": 1}], "v2": phases(stage="testing_policy", extra=[1])})
            clients = [azure(max_calls=20, model_tariffs=TARIFFS,
                             on_profile_attempt=lambda role, params: store.reserve_meta_attempt(rid, role, params),
                             on_metered_usage=lambda ticket, *counts: store.record_usage(rid, ticket, *counts)) for _ in range(2)]
            with mock.patch("rsi.model._post", post), mock.patch("rsi.model.asyncio.sleep", mock.AsyncMock()):
                await asyncio.gather(*(client("R8", {}) for client in clients for _ in range(5)))
            report = store.usage_report(store.get(rid))
            self.assertEqual((store.attempts(rid), self.send(store, rid, "R1")), (0, 1))
        self.assertEqual((report["meta"]["attempts"], report["meta"]["attempts_without_usage"]), (11, 1))
        self.assertEqual((report["meta"]["complete"], report["all"]["estimated_cost_range_usd"]), (False, None))
        self.assertEqual(report["total"]["attempts"], 0)
        self.assertEqual(sorted(_spent(c) is None for c in clients), [False, True])

    def test_usage_logged_before_phases_were_told_apart_is_not_assigned_to_one(self):
        with Store(self.path) as store:
            rid = store.begin("p", {}, self.cfg)["id"]
            store.save(rid, {"phase": "review", "rounds": [{"round": 1}], "v2": phases([1, 2], stage="final", extra=[2])})
            for role in ("R8", "R8", "POLICY", "R9"):
                self.send(store, rid, role)
            for scope, where in (("round:1", "role='R8'"), ("final", "role!='R8'")):
                store.db.execute(f"UPDATE request_usage SET scope=? WHERE {where}", (scope,))
            store.db.execute("UPDATE attempts SET count=count+1 WHERE role='R8'")
        saved = self.path.read_bytes()
        with Store(self.path, read_only=True) as store:
            record = store.get(rid)
            report = store.usage_report(record)
            self.assertEqual([(r["round"], r["phase"], r["usage"]) for r in report["rounds"]], [(1, 1, None), (2, 1, None), (3, 2, None)])
            self.assertEqual((report["unattributed"]["attempts"], report["unattributed"]["attempts_without_usage"]), (3, 1))
            self.assertEqual([(r["phase"], r["usage"]["attempts"]) for r in report["policy"]], [(None, 1)])
            self.assertEqual((set(report["final"]["by_role"]), report["total"]["attempts"]), ({"R9"}, 5))
            # With a single phase the same rows have only one possible place.
            record["checkpoint"]["v2"] = phases(stage="final", extra=[1])
            [row] = store.usage_report(record)["rounds"]
            self.assertEqual((row["phase"], row["phase_round"], row["usage"]["attempts"]), (1, 1, 2))
        self.assertEqual(self.path.read_bytes(), saved)

    def test_a_trial_of_the_policy_role_stays_with_the_role_search(self):
        with Store(self.path) as store:
            rid = store.begin("p", {}, self.cfg)["id"]
            for phase in ("rsi_model_search", "role_validation"):
                store.save(rid, {"phase": phase})
                self.send(store, rid, "POLICY")
            store.save(rid, {"phase": "finalize", "rounds": [{"round": 1}], "v2": phases(stage="testing_policy", extra=[1])})
            self.send(store, rid, "POLICY")
            self.send(store, rid, "POLICY", meta=True)
            report = store.usage_report(store.get(rid))
            self.assertEqual([report[k]["by_role"]["POLICY"]["attempts"] for k in ("rsi_model_search", "role_validation", "meta")], [1] * 3)
            self.assertEqual([(r["phase"], r["usage"]["attempts"]) for r in report["policy"]], [(1, 1)])
            self.assertEqual([report[k]["attempts"] for k in ("total", "meta", "all")], [3, 1, 4])
            # Before v2.5 the proposal was logged as final. It is told apart from the trials all the same.
            store.db.execute("UPDATE request_usage SET scope='final' WHERE scope='policy:1'")
            report = store.usage_report(store.get(rid))
        self.assertEqual([(r["phase"], r["usage"]["attempts"]) for r in report["policy"]], [(None, 1)])
        self.assertEqual((report["rsi_model_search"]["attempts"], report["final"]["attempts"], report["total"]["attempts"]), (1, 0, 3))

    def test_a_v2_run_that_ended_in_its_role_search_reports_what_it_was_charged(self):
        with Store(self.path) as store:
            rid = store.begin("p", {}, {**self.cfg, "v2": {"phases": 2}})["id"]
            store.save(rid, {"phase": "rsi_model_search"})
            self.send(store, rid, "R7")
            report = store.usage_report(store.get(rid))
            self.assertEqual((report["meta"]["attempts"], report["meta"]["by_phase"], report["meta"]["complete"]), (0, [], True))
            self.assertEqual((report["all"]["attempts"], report["all"]["complete"]), (1, True))
            self.assertAlmostEqual(report["all"]["estimated_cost_usd"], .0011)
            self.send(store, rid, "R7", measured=False)  # The process died before the answer.
            report = store.usage_report(store.get(rid))
        self.assertEqual([report[k]["attempts"] for k in ("rsi_model_search", "total", "meta", "all")], [2, 2, 0, 2])
        self.assertEqual((report["all"]["complete"], report["all"]["estimated_cost_range_usd"]), (False, None))

    def test_benchmark_requests_that_were_never_logged_are_neither_complete_nor_free(self):
        stats = {"attempts": 4, "input_tokens": 1, "output_tokens": 1}
        running = [{"stage": "benchmark", "status": "interrupted"}]
        changes = {"counted": ({"meta_usage": {"total": {"requests": 9}}, "benchmark": []}, 9),
                   "client totals": ({"benchmark": [{"usage": {"current": stats, "proposed": stats}}]}, 8),
                   "no count": ({"benchmark": [{"status": "tie"}]}, None),
                   "interrupted": ({"outcome": "interrupted", "verification": running}, None)}
        with Store(self.path) as store:
            record = store.begin("p", {}, self.cfg)
            for name, (change, count) in changes.items():
                with self.subTest(name):
                    record["checkpoint"] = {"rounds": [], "v2": phases([1], changes=[{"phase": 1, **change}])}
                    report = store.usage_report(record)
                    for part in ("meta", "all"):
                        self.assertEqual((report[part]["complete"], report[part]["estimated_cost_range_usd"]), (False, None))
                        self.assertEqual(report[part]["attempts_without_usage"], count or 0)
                    [row] = report["meta"]["by_phase"]
                    self.assertEqual((row["phase"], row["usage"] is None), (1, count is None))
                    self.assertEqual(report["total"]["estimated_cost_usd"], 0)
            # A change that ran no comparison spent nothing.
            record["checkpoint"]["v2"] = phases([1], changes=[{"phase": 1, "outcome": "no_benchmark", "verification": running}])
            meta = store.usage_report(record)["meta"]
            self.assertEqual((meta["complete"], meta["estimated_cost_usd"], meta["by_phase"]), (True, 0, []))

    def test_v1_reports_have_no_new_parts(self):
        with Store(self.path) as store:
            rid = store.begin("p", {}, self.cfg)["id"]
            store.save(rid, {"phase": "swarm", "rounds": [{"round": 1}]})
            self.send(store, rid, "R8")
            report = store.usage_report(store.get(rid))
        self.assertEqual([set(r) for r in report["rounds"]], [{"round", "usage"}] * 2)
        self.assertFalse({"policy", "meta", "all"} & set(report))


def rows(*costs, usd=True):
    """Repetitions from ((current USD, proposed USD), ...). A cost is one number or a range."""
    def part(value):
        low, high = value if isinstance(value, tuple) else (value, value)
        return {"requests": 10, "tokens": 100, **({"usd": value and {"min": low, "max": high}} if usd else {})}
    return [[{"cost": {"current": part(a), "proposed": part(b)}}] for a, b in costs]


class SavingTest(unittest.IsolatedAsyncioTestCase):
    def test_priced_comparisons_are_judged_in_usd_alone(self):
        for name, costs, saved, reduction in (
                ("same requests, cheaper", rows((.5, .3), (.5, .3), (.52, .31)), True, .19),
                ("within the variation", rows((.5, .4), (.7, .4), (.5, .4)), False, .1),
                ("dearer", rows((.3, .5)), False, -.2),
                ("equal", rows((.3, .3)), False, 0),
                ("range still shows it", rows(((.5, .52), (.3, .32))), True, .18),
                ("range leaves it open", rows(((.3, .6), (.2, .4))), None, -.1),
                ("range rules it out", rows(((.3, .4), (.5, .6))), False, -.3)):
            with self.subTest(name):
                verdict = cost_saving(costs)
                self.assertEqual((verdict["saved"], verdict["unit"], verdict["reduction"]), (saved, "usd", reduction))
                json.dumps(verdict)

    def test_a_missing_price_or_measurement_is_never_a_saving(self):
        fewer = rows((.5, None))
        fewer[0][0]["cost"]["proposed"].update(requests=1, tokens=1)
        self.assertIsNone(cost_saving(fewer)["saved"])
        del fewer[0][0]["cost"]["proposed"]["usd"]
        self.assertIsNone(cost_saving(fewer)["saved"])
        fewer[0][0]["cost"]["proposed"] = None
        self.assertIsNone(cost_saving(fewer)["saved"])

    def test_without_tariffs_the_records_keep_their_shape(self):
        client = mock.Mock(stats={"attempts": 3, "input_tokens": 5, "output_tokens": 1, "attempts_without_usage": 0})
        self.assertEqual(_spent(client), {"requests": 3, "tokens": 6})
        self.assertEqual(_actual_usage([client.stats]), {"requests": 3, "tokens": 6, "requests_without_usage": 0, "complete": True})
        self.assertEqual(set(cost_saving(rows((1, 1), usd=False))), {"saved", "reduction", "variation", "tokens_not_higher", "totals"})

    async def spend(self, replies, calls, tariffs=TARIFFS):
        """One client's usage after the first call and at the end."""
        model = azure(model_tariffs=tariffs)
        with mock.patch("rsi.model._post", side_effect=replies), mock.patch("rsi.model.asyncio.sleep", mock.AsyncMock()):
            await model("R8", {})
            shared = _spent(model)
            for _ in range(calls - 1):
                await model("R8", {})
        return model, shared

    async def test_segments_price_retries_cache_and_long_context_per_request(self):
        billed = HTTPError("x", 500, "", {}, io.BytesIO(json.dumps(
            {"usage": answer()["usage"]}).encode()))
        model, shared = await self.spend([answer(1000, 10, 400, 100), billed, answer(1001, 10)], 2)
        self.assertEqual(shared["usd"], {"min": .00715, "max": .00715})  # 500*10 + 400*1 + 100*12.5 + 10*50
        self.assertEqual(_spent(model, shared), {"requests": 2, "tokens": 1113, "usd": {"min": .02187, "max": .02187}})
        # The shared segment is in the client's total once, and the control arm adds its own requests.
        control, _ = await self.spend([answer()], 1)
        total = _actual_usage([model.stats, control.stats])
        self.assertEqual((total["requests"], total["usd"]), (4, {"min": .03012, "max": .03012}))
        change = {"benchmark": [{"cost": {"total": total}}], "cost_runs": [[{"cost": {"total": total}}]]}
        self.assertEqual(_meta_usage(change)["total"]["usd"], {"min": .06024, "max": .06024})

    async def test_unmeasured_and_unpriced_requests_have_no_cost(self):
        lost, _ = await self.spend([TimeoutError(), answer()], 1)
        self.assertEqual((_spent(lost), _actual_usage([lost.stats])["usd"]), (None, None))
        unpriced, shared = await self.spend([answer(), answer()], 2, {"other": TARIFFS["m"]})
        self.assertEqual((shared["usd"], _spent(unpriced, shared)), (None, {"requests": 1, "tokens": 102, "usd": None}))
        unknown = answer()
        del unknown["usage"]["input_tokens_details"]
        model, _ = await self.spend([unknown], 1)
        self.assertEqual(_spent(model)["usd"], {"min": .0002, "max": .00135})
        self.assertNotIn("estimated_cost_range_usd", azure().stats)


def audit_payload():
    rule = {"step": "a", "path": [], "reason": "Hold the input of the step fixed", "source": "experiment", "frozen_value": "x"}
    plan = {"step": "b", "action": "Replace the separator that the step uses with a single one", "expected_behavior": "One separator is left"}
    contract = {"expected_behavior": "One separator is left", "risk": "The text may lose every one of its separators",
                "component_roles": {"b": "Replace the separator that the step uses with a single one"}, "preserve": [rule], "new_component_role": None}
    steps = {"steps": [{"id": "a", "op": "select", "arg": "text", "sources": ["input"]}]}
    return {"spec": {"guide": "Keep one  separator."}, "input": {"same_as": "a value of the user"},
            "experiment": {"ids": ["i1"], "risk": contract["risk"] + ".", "component_roles": deepcopy(contract["component_roles"]),
                           "preserve": [deepcopy(rule)], "reviewed_plan": deepcopy(plan)},
            "checklist": [{"id": "i2", "repair_plan": {**plan, "step": "c"}}, {"id": "i1", "repair_plan": plan}],
            "step_context": {"active_item": "i1", "step_before_pipeline": deepcopy(steps)}, "baseline_pipeline": steps,
            "intervention": contract, "before_output": "a--b", "after_output": "a-b"}


def restore(payload):
    """What a reader of the request gets by following every reference."""
    out = deepcopy(payload)
    for field in ("experiment", "step_context"):
        for key, value in out.get(field, {}).items():
            if isinstance(value, dict) and set(value) == {"same_as"}:
                found = payload
                for name, item in re.findall(r"(\w+)(?:\[id=(\w+)\])?", value["same_as"]):
                    found = found[name]
                    if item:
                        [found] = [row for row in found if row["id"] == item]
                out[field][key] = found
    return out


class AuditRequestTest(unittest.IsolatedAsyncioTestCase):
    async def sent(self, role, payload, v2):
        model = azure(v2_planning=v2)
        model.request = mock.AsyncMock()
        await model(role, payload)
        request = model.request.call_args.args[1]
        return request["instructions"].removeprefix(model.prompts[role]), request["input"].split("\n", 1)[1]

    async def test_v2_sends_each_repeated_value_once_without_losing_any(self):
        payload = audit_payload()
        before = deepcopy(payload)
        note, text = await self.sent("R8", payload, True)
        sent = json.loads(text)
        self.assertEqual((payload, restore(sent), note), (before, before, "\n" + R8_REFERENCES))
        self.assertEqual({key: value["same_as"] for key, value in sent["experiment"].items() if isinstance(value, dict)},
                         {"component_roles": "intervention.component_roles", "preserve": "intervention.preserve",
                          "reviewed_plan": "checklist[id=i1].repair_plan"})
        self.assertEqual(sent["step_context"]["step_before_pipeline"], {"same_as": "baseline_pipeline"})
        # The risk differs by one character, so it stays. Equal in Python is not enough either.
        self.assertEqual((sent["experiment"]["risk"], sent["input"]), (before["experiment"]["risk"], before["input"]))
        payload["experiment"]["preserve"][0]["frozen_value"] = True
        payload["intervention"]["preserve"][0]["frozen_value"] = 1
        self.assertIs(json.loads((await self.sent("R8", payload, True))[1])["experiment"]["preserve"][0]["frozen_value"], True)

    async def test_other_requests_and_v1_keep_their_content(self):
        payload = audit_payload()
        plain = json.dumps(payload, ensure_ascii=False)
        self.assertEqual(await self.sent("R8", payload, False), ("", plain))
        self.assertEqual(await self.sent("TASK", payload, True), ("", plain))  # the pipeline runs on this text later
        self.assertEqual(await self.sent("R3", payload, True), ("", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))
        small = {"experiment": {"preserve": []}, "intervention": {"preserve": []}, "checklist": []}
        self.assertEqual(await self.sent("R8", small, True), ("", json.dumps(small, separators=(",", ":"))))


if __name__ == "__main__":
    unittest.main()
