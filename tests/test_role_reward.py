import unittest

from rsi.role_reward import align_roles


def cfg(name):
    return {"model": name, "reasoning_effort": "low", "max_output_tokens": 500}


def arm(name, features):
    return {"parameters": cfg(name), "complete": True, "correct": sum(features),
            "outcomes": [{"case_id": f"probe-{i}", "status": "correct" if v else "wrong"}
                         for i, v in enumerate(features)]}


def repeated(profile, *, cost=None, correct=True):
    out = [{"repeat": run, "case_id": case, "status": "correct" if correct or run == 1 else "wrong"}
           for run in range(1, 3) for case in ("one", "two")]
    return {"parameters": profile, "outcomes": out, "correct": sum(o["status"] == "correct" for o in out),
            "complete": True, "mean_usd_upper": cost, "mean_usd_list": cost}


def progressive(rows, local):
    return {"strategy": "progressive", "repeats": 2, "trials": {"R3": rows}, "role_parameters": {"R3": local}}


def task_result(scores, *, called=("R3", "R8"), valid=True, blocked=False):
    return {"scores": {str(i): value for i, value in enumerate(scores)},
            "called": dict.fromkeys(called, 1), "valid": valid,
            "release_blocked": blocked, "reasons": ["new blocker"] if blocked else []}


class RoleRewardTest(unittest.IsolatedAsyncioTestCase):
    async def test_stop_before_challengers_after_confirmed_local_and_system_ceiling(self):
        baseline, other = cfg("base"), cfg("other")
        for strategy, expected in [("progressive", 1), ("exhaustive", 2)]:
            report = {**progressive([repeated(baseline), repeated(other)], baseline), "strategy": strategy}
            calls = []
            async def evaluate(params):
                calls.append(params["R3"])
                return task_result([1, 1])
            result = await align_roles(report, {"R3": baseline}, evaluate, 2)
            self.assertEqual(len(calls), expected)
            info = result["alignment"]["roles"]["R3"]
            if strategy == "progressive":
                self.assertEqual(info["stop_reason"], "confirmed_perfect_accuracy")
                self.assertEqual(info["untested"], [other])
                self.assertEqual(info["ceiling_evidence"]["local_correct"], 4)

    async def test_efficiency_tie_requires_an_exercised_valid_perfect_pair(self):
        low = cfg("same")
        high = {**low, "reasoning_effort": "high"}
        other = cfg("other")
        for before, after, expected in [
            (task_result([1, 1]), task_result([1, 1]), "validated_lower_effort"),
            (task_result([1, 1]), task_result([1, 0]), "case_regression"),
            (task_result([1, 1]), task_result([1, 1], called=("R8",)), "role_unexercised"),
            (task_result([1, 1]), task_result([1, 1], blocked=True), "new_release_blocker"),
            (task_result([1, 1], blocked=True), task_result([1, 1], blocked=True), "no_quality_gain"),
            (task_result([1, 1]), task_result([1]), "incomplete_pairs"),
        ]:
            with self.subTest(basis=expected):
                # An early stop at low can leave the existing high profile locally unmeasured.
                report = progressive([repeated(other), repeated(low)], low)
                async def evaluate(params):
                    return before if params["R3"] == high else after
                result = await align_roles(report, {"R3": high}, evaluate, 1)
                decision = result["alignment"]["roles"]["R3"]["comparisons"][0]
                self.assertEqual(decision["candidate"], low)
                self.assertEqual(decision["basis"], expected)
                accepted = expected == "validated_lower_effort"
                self.assertEqual(decision["accepted"], accepted)
                self.assertEqual(result["role_parameters"]["R3"], low if accepted else high)

    async def test_priced_winner_on_ceiling_validates_only_the_cheaper_candidate(self):
        baseline, cheap, third = (cfg(s) for s in ("baseline", "cheap", "third"))
        report = progressive([repeated(baseline, cost=.1), repeated(third, cost=.15), repeated(cheap, cost=.02)], cheap)
        calls = []
        async def evaluate(params):
            calls.append(params["R3"])
            return task_result([1, 1])
        result = await align_roles(report, {"R3": baseline}, evaluate, 3)
        self.assertEqual(calls, [baseline, cheap])
        self.assertEqual(result["selection"]["R3"]["basis"], "validated_lower_estimated_cost")
        self.assertEqual(result["alignment"]["roles"]["R3"]["untested"], [third])

    async def test_incomplete_repeats_cannot_promote_or_suppress_other_trials(self):
        baseline, other = cfg("base"), cfg("other")
        for malformed in (baseline, other):
            rows = [repeated(baseline), repeated(other)]
            bad = next(r for r in rows if r["parameters"] == malformed)
            bad["outcomes"][2]["repeat"] = 1
            report = progressive(rows, other)
            calls = []
            async def evaluate(params):
                calls.append(params["R3"])
                return task_result([1])
            result = await align_roles(report, {"R3": baseline}, evaluate, 1)
            # A perfect validation leaves only a cheaper option to test, and other has no known price.
            self.assertEqual(calls, [baseline] if malformed == baseline else [])
            self.assertEqual(result["role_parameters"]["R3"], baseline)
            if malformed == baseline:
                info = result["alignment"]["roles"]["R3"]
                self.assertEqual(info["stop_reason"], "validation_ceiling")
                self.assertNotIn("local_repeats", info["ceiling_evidence"])

    async def test_pairwise_preference_changes_next_choice_and_preserves_context(self):
        rows = [arm("base", [0, 0, 1]), arm("b", [1, 1, 0]), arm("a", [1, 1, 0]), arm("c", [0, 0, 1])]
        report = {"trials": {"R3": rows, "R8": [arm("base", [1]), arm("audit", [1])]},
                  "role_parameters": {"R3": cfg("a"), "R8": cfg("audit")}}
        start = {"R3": cfg("base"), "R8": cfg("base"), "R6": cfg("fixed")}
        calls = []
        async def evaluate(params):
            calls.append((params["R3"]["model"], params["R8"]["model"]))
            self.assertEqual(params["R6"], cfg("fixed"))
            return task_result({"base": [1, 0], "a": [0, 0], "c": [1, 1]}[params["R3"]["model"]])

        result = await align_roles(report, start, evaluate, 2)
        self.assertEqual(calls, [("base", "base"), ("a", "base"), ("c", "base"),
                                 ("c", "base"), ("c", "audit")])
        self.assertEqual(result["role_parameters"], {"R3": cfg("c"), "R8": cfg("base")})
        self.assertEqual(result["local_role_search"], report)
        role = result["alignment"]["roles"]["R3"]
        self.assertEqual(role["untested"], [cfg("b")])
        self.assertEqual(role["rejected"], [cfg("a")])
        self.assertGreater(role["weights"][2], role["weights"][0])
        self.assertTrue(any(p["gradient_applied"] for p in role["preferences"]))
        self.assertEqual(result["alignment"]["roles"]["R8"]["preferences"], [])
        self.assertEqual(start["R3"], cfg("base"))

    async def test_invalid_pairs_and_no_improvement_cannot_promote(self):
        base = task_result([0, 1, 0])
        for after, expected in [
            (task_result([1, 1, 1], valid=False), "invalid_validation"),
            (task_result([1, 1]), "incomplete_pairs"),
            (task_result([1, 1, 1], called=("R8",)), "role_unexercised"),
            (task_result([0, 1, 0]), "no_quality_gain"),
            (task_result([1, 0, 1]), "case_regression"),
            (task_result([1, 1, 1], blocked=True), "new_release_blocker"),
        ]:
            with self.subTest(reason=expected):
                report = {"trials": {"R3": [arm("base", [1, 0]), arm("x", [1, 1])]},
                          "role_parameters": {"R3": cfg("x")}}
                async def evaluate(params):
                    return base if params["R3"] == cfg("base") else after
                result = await align_roles(report, {"R3": cfg("base")}, evaluate, 2)
                info = result["alignment"]["roles"]["R3"]
                self.assertEqual(info["comparisons"][0]["basis"], expected)
                self.assertEqual(result["role_parameters"]["R3"], cfg("base"))
                if expected != "case_regression":
                    self.assertEqual(info["preferences"], [])

    async def test_an_invalid_incumbent_trial_buys_no_candidate_trial(self):
        report = {"trials": {"R3": [arm("base", [1, 0]), arm("x", [1, 1]), arm("y", [1, 1])]},
                  "role_parameters": {"R3": cfg("x")}}
        calls = []

        async def evaluate(params):
            calls.append(params["R3"])
            return task_result([1, 1], valid=params["R3"] != cfg("base"))
        result = await align_roles(report, {"R3": cfg("base")}, evaluate, 2)
        info = result["alignment"]["roles"]["R3"]
        self.assertEqual(calls, [cfg("base")])
        self.assertEqual((info["stop_reason"], info["comparisons"]), ("invalid_incumbent_validation", []))
        self.assertEqual(info["untested"], [cfg("x"), cfg("y")])
        self.assertEqual(result["role_parameters"]["R3"], cfg("base"))

    async def test_untested_incumbent_generates_no_local_training_signal(self):
        report = {"trials": {"R3": [arm("other", [1, 0])]}, "role_parameters": {"R3": cfg("other")}}
        async def evaluate(params):
            return task_result([int(params["R3"] == cfg("other"))])
        result = await align_roles(report, {"R3": cfg("base")}, evaluate, 1)
        info = result["alignment"]["roles"]["R3"]
        self.assertEqual(info["selected"], cfg("other"))
        self.assertEqual(info["preferences"], [])
        self.assertEqual(info["weights"], info["initial_weights"])

    async def test_no_alternative_requires_no_global_validation(self):
        report = {"trials": {"R8": [arm("base", [1]), arm("wrong", [0])]},
                  "role_parameters": {"R8": cfg("base")}}
        async def evaluate(params):
            self.fail("No alternative profile to evaluate")
        result = await align_roles(report, {"R8": cfg("base")}, evaluate, 1)
        self.assertEqual(result["role_parameters"], {"R8": cfg("base")})
        self.assertEqual(result["alignment"]["roles"]["R8"]["excluded"], [cfg("wrong")])

    async def test_a_cost_saving_needs_five_percent_of_the_list_price(self):
        baseline, cheap = cfg("baseline"), cfg("cheap")
        for price, accepted in ((.097, False), (.095, True), (.094, True)):
            with self.subTest(price=price):
                rows = [repeated(baseline, cost=.1), repeated(cheap, cost=price)]
                rows[1]["mean_usd_upper"] = .001  # The measured price, with cache hits, does not decide.
                calls = []
                async def evaluate(params):
                    calls.append(params["R3"])
                    return task_result([1, 1])
                result = await align_roles(progressive(rows, cheap), {"R3": baseline}, evaluate, 2)
                self.assertEqual(calls, [baseline, cheap] if accepted else [baseline])
                self.assertEqual(result["role_parameters"]["R3"], cheap if accepted else baseline)
                if not accepted:
                    self.assertEqual(result["alignment"]["roles"]["R3"]["stop_reason"], "confirmed_perfect_accuracy")

    async def test_unprobed_incumbent_on_a_perfect_validation_runs_no_trial_that_cannot_be_accepted(self):
        # The incumbent keeps its larger output limit, so no probed profile can win on efficiency.
        incumbent = {**cfg("base"), "max_output_tokens": 6000}
        rows = [repeated(cfg("base"), cost=.01), repeated(cfg("other"), cost=.001)]
        # An imperfect incumbent is compared; once a candidate validates perfectly, the rest are not tried.
        for scores, expected_calls in (([1, 1], 1), ([1, 0], 2)):
            with self.subTest(scores=scores):
                calls = []
                async def evaluate(params):
                    calls.append(params["R3"])
                    return task_result(scores if params["R3"] == incumbent else [1, 1])
                result = await align_roles(progressive(rows, cfg("other")), {"R3": incumbent}, evaluate, 2)
                info = result["alignment"]["roles"]["R3"]
                self.assertEqual(len(calls), expected_calls)
                if scores == [1, 1]:
                    self.assertEqual(info["stop_reason"], "validation_ceiling")
                    self.assertEqual(info["ceiling_evidence"], {"parameters": incumbent, "validation": task_result([1, 1])})
                    self.assertEqual(info["untested"], [cfg("base"), cfg("other")])
                    self.assertEqual(result["role_parameters"]["R3"], incumbent)
