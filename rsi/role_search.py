"""Measure candidate RSI role profiles on paired, locally scored cases before a run."""
import json
import math

from .fewshot import canonical, held_out
from .model import BudgetExceeded, ROLES, call_parameters
from .parameters import matches
from .role_bench import builtin_cases, score_case
from .search_policy import MIN_COST_SAVING, effort_tiers, search_policy


BUILTIN_ROLES = ("R3", "R7", "R8")
# A probe's measured upper price, and its price with every input token uncached.
PRICES = ("cost_usd_upper", "cost_usd_list")


def _choices(raw, name):
    if not isinstance(raw, list) or not raw or any(not isinstance(x, str) or not x.strip() for x in raw):
        raise ValueError(f"rsi_model_search.{name} requires a nonempty list of names")
    if len(set(raw)) != len(raw):
        raise ValueError(f"Duplicate entry in rsi_model_search.{name}")
    return list(raw)


def _validate_cases(role, cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Supply calibration cases for {role}")
    ids = set()
    for i, case in enumerate(cases):
        if not isinstance(case, dict) or set(case) - {"id", "payload", "checks"}:
            raise ValueError(f"Invalid calibration case for {role}")
        if not isinstance(case.get("payload"), dict) or not isinstance(case.get("checks"), list) or not case["checks"]:
            raise ValueError(f"{role} cases require a payload and nonempty checks")
        if "id" in case and (not isinstance(case["id"], str) or not case["id"].strip()):
            raise ValueError(f"Invalid calibration case id for {role}")
        case_id = case.get("id", f"{role}-{i + 1}")
        if case_id in ids:
            raise ValueError(f"Duplicate calibration case ID for {role}: {case_id}")
        ids.add(case_id)
        for check in case["checks"]:
            if not isinstance(check, dict) or set(check) != {"path", "equals"}:
                raise ValueError(f"Invalid expected check in {role}")
            if not isinstance(check["path"], list) or any(
                not (isinstance(key, str) or type(key) is int and key >= 0) for key in check["path"]
            ):
                raise ValueError(f"Invalid expected path in {role}")


def validate_role_search(raw):
    if isinstance(raw, list):
        raw = {"models": raw}
    keys = {"models", "reasoning_efforts", "max_output_tokens", "roles", "role_cases", "strategy", "repeats", "reuse"}
    if not isinstance(raw, dict) or raw.keys() - keys:
        raise ValueError("Invalid rsi_model_search configuration")
    models = _choices(raw.get("models"), "models")
    strategy, repeats = search_policy(raw)
    defaults = ["low", "medium", "high"] if strategy == "progressive" else ["low", "medium"]
    efforts = _choices(raw.get("reasoning_efforts", defaults), "reasoning_efforts")
    roles = _choices(raw.get("roles", list(BUILTIN_ROLES)), "roles")
    if set(roles) - (ROLES - {"TASK"}):
        raise ValueError("rsi_model_search roles must be known RSI optimizer roles")
    cap = raw.get("max_output_tokens", 1500)
    reuse = raw.get("reuse", True)
    if type(reuse) is not bool:
        raise ValueError("rsi_model_search.reuse must be true or false")
    role_cases = raw.get("role_cases", {})
    if not isinstance(role_cases, dict) or role_cases.keys() - set(roles):
        raise ValueError("role_cases must map selected roles to their calibration cases")
    for role in roles:
        if role in role_cases:
            _validate_cases(role, role_cases[role])
        elif role not in BUILTIN_ROLES:
            raise ValueError(f"No built-in cases for {role}; supply role_cases.{role}")
    config = {"models": models, "reasoning_efforts": efforts, "max_output_tokens": cap,
              "roles": roles, "role_cases": role_cases, "strategy": strategy, "repeats": repeats, "reuse": reuse}
    _profiles(config)  # Use the same parameter validation as an actual Azure role call.
    return config


def role_case_identities(raw):
    """(key, value) for every value a calibration payload carries under an input or source_id key, at any depth.

    These keys name a case's input and its origin, as in payload.input, case.input and examples[].sources.input.
    Other text is not searched, and a case's own local id is not an origin.
    """
    found = []

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("input", "source_id"):
                    found.append((key, item))
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    cases = raw.get("role_cases") if isinstance(raw, dict) else None
    if isinstance(cases, dict):
        walk([case.get("payload") for rows in cases.values() if isinstance(rows, list)
              for case in rows if isinstance(case, dict)])
    return found


def role_case_objects(raw):
    """Every JSON object and array a calibration payload sends, the payload itself included, at any depth.

    An input sent whole is the same data under any key or none, so these are compared with case inputs too.
    Strings and other scalars are not: they occur in unrelated data. Nor are empty objects and arrays.
    """
    found = []

    def walk(value):
        if isinstance(value, (dict, list)):
            if value:
                found.append(value)
            for item in value.values() if isinstance(value, dict) else value:
                walk(item)
    cases = raw.get("role_cases") if isinstance(raw, dict) else None
    if isinstance(cases, dict):
        for rows in cases.values():
            for case in rows if isinstance(rows, list) else []:
                if isinstance(case, dict):
                    walk(case.get("payload"))
    return found


def check_held_out_role_cases(manifest):
    """Refuse calibration payloads that carry the input of a held-out case, or a source_id naming its source.

    Role candidates receive them before R1, so the held-out cases would no longer be unseen. As in the manifest,
    a case without a source_id is its own source. An object or array input is also found whole under any key.
    """
    held = {}
    for split, case in held_out(manifest):
        held.setdefault(("input", canonical(case["input"])), (split, case["id"]))
        held.setdefault(("source_id", canonical(case.get("source_id", case["id"]))), (split, case["id"]))
    search = manifest.get("rsi_model_search")
    for key, value in [*role_case_identities(search), *(("input", value) for value in role_case_objects(search))]:
        found = held.get((key, canonical(value)))
        if found:
            raise ValueError(f"rsi_model_search.role_cases repeats the {key} of {found[0]} case {found[1]!r}")


def _profiles(config):
    return [
        call_parameters({"model": model, "reasoning_effort": effort,
                         "max_output_tokens": config["max_output_tokens"]}, None)
        for model in config["models"] for effort in config["reasoning_efforts"]
    ]


def _cases(config, role):
    if role in config["role_cases"]:
        return config["role_cases"][role]
    return builtin_cases(role)


def trial_count(config):
    """Upper bound on logical trials; a missing deployment can short-circuit dispatch."""
    return config["repeats"] * len(_profiles(config)) * sum(len(_cases(config, role)) for role in config["roles"])


def _schedule(role, cases, profiles, repeats):
    for rep in range(1, repeats + 1):
        for case_no, case in enumerate(cases):
            seq = (rep - 1) * len(cases) + case_no
            # Rotate model order to distribute warm-cache advantages within an effort tier.
            for offset in range(len(profiles)):
                index = (seq + offset) % len(profiles)
                p = profiles[index]
                identity = [role, p["model"], p["reasoning_effort"], p["max_output_tokens"], case_no]
                if rep > 1:
                    identity.append(rep)
                key = json.dumps(identity, separators=(",", ":"))
                yield key, index, rep, case.get("id", f"{role}-{case_no + 1}"), case


def _needed(schedule, profiles, completed, missing):
    return sum(key not in completed and profiles[index]["model"] not in missing
               for key, index, *_ in schedule)


def minimum_trials(config, completed=None):
    """Budget needed to complete the first effort tier for every role, including on resume."""
    completed = completed or {}
    missing = {o["parameters"]["model"] for o in completed.values() if o["status"] == "deployment_unavailable"}
    first = effort_tiers(_profiles(config), config["strategy"])[0]
    if not completed:
        return len(first) * config["repeats"] * sum(len(_cases(config, role)) for role in config["roles"])
    return sum(_needed(_schedule(role, _cases(config, role), first, config["repeats"]), first, completed, missing)
               for role in config["roles"])


async def _observe(role, profile, case, custom, call_one):
    try:
        response, prices = await call_one(role, profile, case["payload"])
        price = {key: prices.get(key) for key in PRICES}
    except BudgetExceeded:
        raise
    except (RuntimeError, ValueError, OSError) as err:
        reason = str(err)
        missing = "HTTP 404" in reason and "code=deploymentnotfound" in reason.lower()
        return {"status": "deployment_unavailable" if missing else "call_error", "error": reason}

    try:
        correct = matches(response, case["checks"]) if custom else await score_case(role, case, response)
    except BudgetExceeded:
        raise
    except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as err:
        return {"status": "score_error", "error": str(err), **price, "response": response}
    return {"status": "correct" if correct else "wrong", **price, "response": response}


def _summarize(profile, outcomes):
    correct = sum(o["status"] == "correct" for o in outcomes)
    graded = sum(o["status"] in ("correct", "wrong") for o in outcomes)
    complete = graded == len(outcomes)

    def mean(key):
        # Observations stored before the list price existed lack it, so their mean is unknown.
        prices = [o.get(key) for o in outcomes]
        priced = complete and all(type(p) in (int, float) and math.isfinite(p) and p >= 0 for p in prices)
        return sum(prices) / len(prices) if priced else None
    return {"parameters": profile, "samples": len(outcomes), "graded": graded, "correct": correct,
            "accuracy": correct / len(outcomes) if complete else None, "complete": complete,
            "mean_usd_upper": mean("cost_usd_upper"), "mean_usd_list": mean("cost_usd_list"), "outcomes": outcomes}


def _choose(rows, incumbent):
    qualified = [r for r in rows if r["complete"] and r["correct"] > 0]
    if not qualified:
        return None, {"basis": "no_qualified_profile", "quality_ties": []}
    best = max(r["correct"] for r in qualified)
    tied = [r for r in qualified if r["correct"] == best]
    ties = [r["parameters"] for r in tied] if len(tied) > 1 else []
    if len(tied) == 1:
        return tied[0]["parameters"], {"basis": "quality", "quality_ties": ties}
    if all(r["mean_usd_list"] is not None for r in tied):
        # A saving under MIN_COST_SAVING is within run-to-run variation and does not decide.
        minimum = min(r["mean_usd_list"] for r in tied)
        tied = [r for r in tied if r["mean_usd_list"] * (1 - MIN_COST_SAVING) <= minimum]
        if len(tied) == 1:
            return tied[0]["parameters"], {"basis": "measured_cost", "quality_ties": ties}
    if any(r["parameters"] == incumbent for r in tied):
        return incumbent, {"basis": "incumbent", "quality_ties": ties}
    return tied[0]["parameters"], {"basis": "declared_order", "quality_ties": ties}


async def search_roles(config, incumbent, call_one, completed, save, *, max_new_trials=None):
    """Finish the same repeated probes on a tier before deciding whether to escalate a role."""
    profiles = _profiles(config)
    tiers = effort_tiers(profiles, config["strategy"])
    missing = {o["parameters"]["model"]: o["error"] for o in completed.values()
               if o["status"] == "deployment_unavailable"}
    trials = {role: [] for role in config["roles"]}
    stops = {}
    dispatched = 0
    for tier in tiers:
        for role, rows in trials.items():
            if role in stops:
                continue
            schedule = list(_schedule(role, _cases(config, role), tier, config["repeats"]))
            if max_new_trials is not None and _needed(schedule, tier, completed, missing) > max_new_trials - dispatched:
                stops[role] = "insufficient_tier_budget"
                continue
            buckets = [[] for _ in tier]
            for key, index, repeat, case_id, case in schedule:
                profile = tier[index]
                if key not in completed:
                    if profile["model"] in missing:
                        outcome = {"status": "skipped_unavailable", "error": missing[profile["model"]]}
                    else:
                        outcome = await _observe(role, profile, case, role in config["role_cases"], call_one)
                        dispatched += 1
                        if outcome["status"] == "deployment_unavailable":
                            missing[profile["model"]] = outcome["error"]
                    observation = {**outcome, "role": role, "parameters": profile,
                                   "case_id": case_id, "repeat": repeat}
                    save({**completed, key: observation})
                    completed[key] = observation
                buckets[index].append(completed[key])
            tier_rows = [_summarize(profile, outcomes) for profile, outcomes in zip(tier, buckets)]
            rows.extend(tier_rows)
            if config["strategy"] == "progressive" and any(row["accuracy"] == 1 for row in tier_rows):
                stops[role] = "confirmed_max_accuracy"

    selections, winners = {}, {}
    for role, rows in trials.items():
        winner, decision = _choose(rows, incumbent.get(role))
        tested = [row["parameters"] for row in rows]
        selections[role] = {**decision, "stop_reason": stops.get(role, "profiles_exhausted"),
                            "skipped_profiles": [p for p in profiles if p not in tested]}
        if winner is not None:
            winners[role] = winner
    return {"strategy": config["strategy"], "repeats": config["repeats"],
            "role_parameters": winners, "trials": trials, "selection": selections}
