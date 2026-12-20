"""Choose role parameters by measured calibration quality and estimated Azure cost."""

import math

from .model import ROLES, AzureModel, call_parameters
from .reliability import same_output
from .search_policy import effort_tiers, search_policy
from .usage import RATE_KEYS, meter, price_rates, usage_totals


def normalize_rates(model, rates):
    if (
        not isinstance(rates, dict)
        or not set(RATE_KEYS) <= rates.keys()
        or rates.keys() - {*RATE_KEYS, "cache_write"}
    ):
        raise ValueError(f"Invalid rates for {model}")
    if model.startswith("gpt-6-astra") and "cache_write" not in rates:
        raise ValueError("Astra requires a cache_write rate")
    return price_rates([rates[k] for k in RATE_KEYS], rates.get("cache_write"))


def tariffs(raw):
    if not isinstance(raw, dict):
        raise ValueError("model_tariffs must be an object")
    result = {}
    for model, tariff in raw.items():
        call_parameters({"model": model}, model)
        if not isinstance(tariff, dict) or tariff.keys() - {
            "rates",
            "long_context_above_input_tokens",
        }:
            raise ValueError(f"Invalid tariff for {model}")
        threshold = tariff.get("long_context_above_input_tokens")

        rates = tariff.get("rates")
        if not isinstance(rates, dict):
            raise ValueError(f"Missing rates for {model}")
        short = normalize_rates(
            model, {k: v for k, v in rates.items() if k != "long_context"}
        )
        if "long_context" in rates or threshold is not None:
            if type(threshold) is not int or threshold < 1:
                raise ValueError(
                    "Long pricing requires a positive input-token threshold"
                )
            short["long_context"] = normalize_rates(model, rates.get("long_context"))
        result[model] = {"rates": short, "long_context_above_input_tokens": threshold}
    return result


def read_profiles(documents, default_model):
    settings, prices = {}, {}
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Expected a parameter profile or model tariff sheet")
        tariff_only = set(document) == {"model_tariffs"} and bool(document["model_tariffs"])
        roles = document.get("role_parameters", {})
        if (
            not isinstance(roles, dict)
            or (not roles and not tariff_only)
            or roles.keys() - ROLES
            or settings.keys() & roles.keys()
        ):
            raise ValueError(
                "Expected selected parameters for distinct, known RSI roles"
            )
        settings.update(
            {key: call_parameters(row, default_model) for key, row in roles.items()}
        )
        for model, tariff in tariffs(document.get("model_tariffs", {})).items():
            if model in prices and prices[model] != tariff:
                raise ValueError(f"Conflicting tariffs for {model}")
            prices[model] = tariff
    return settings, prices


def matches(result, checks):
    for check in checks:
        value = result
        for key in check["path"]:
            if (
                isinstance(key, str)
                and isinstance(value, dict)
                and key in value
                or type(key) is int
                and isinstance(value, list)
                and key < len(value)
            ):
                value = value[key]
            else:
                return False
        if not same_output(value, check["equals"]):
            return False
    return True


async def measure_case(role, case, cfg, threshold, env_file):
    # One dispatch per observation keeps calibration budgets independent of provider errors.
    row = meter()

    def record(_ticket, *counts):
        nonlocal row
        row = meter(*counts, threshold=threshold)

    client = AzureModel(
        env_file=env_file,
        model=cfg["model"],
        role_parameters={role: cfg},
        max_calls=1,
        on_metered_usage=record,
    )
    try:
        # One attempt: a retry would need a second request, and its refusal would hide the provider's error.
        response = await client.validation_call(role, case["payload"], cfg)
        result = {"correct": matches(response, case["checks"])}
    except ValueError as err:
        # A reply that arrived, also one cut short (IncompleteResponse), was billed and counts in the mean cost.
        result = {"correct": False, "error": str(err)}
    except (RuntimeError, OSError) as err:
        result = {"correct": False, "error": str(err), "unanswered": True}
    return result, row


async def _measure_tier(role, cases, options, repeats, prices, quality, ceiling, env_file):
    samples = [[] for _ in options]
    measured = [[] for _ in options]
    # Rotate the order across cases and repeats to share warm-cache advantages.
    for seq in range(len(cases) * repeats):
        case = cases[seq % len(cases)]
        for offset in range(len(options)):
            index = (seq + offset) % len(options)
            cfg = options[index]
            threshold = prices[cfg["model"]]["long_context_above_input_tokens"]
            outcome, row = await measure_case(role, case, cfg, threshold, env_file)
            samples[index].append({**outcome, "case_index": seq % len(cases), "repeat": 1 + seq // len(cases)})
            measured[index].append(row)
    trials = []
    for cfg, outcomes, ledger in zip(options, samples, measured):
        usage = usage_totals(ledger, prices[cfg["model"]]["rates"])
        correct = sum(x["correct"] for x in outcomes)
        # A request that got no reply (a 429 is recorded at zero tokens) is no measurement of a reply's cost.
        answered = [row for row, x in zip(ledger, outcomes) if not x.get("unanswered")]
        bounds = usage_totals(answered, prices[cfg["model"]]["rates"])["estimated_cost_range_usd"] if answered else None
        upper = bounds["max"] / len(answered) if bounds else None
        eligible = (
            correct / len(outcomes) >= quality
            and upper is not None
            and (ceiling is None or upper <= ceiling)
        )
        trials.append(
            {
                "parameters": cfg,
                "correct": correct,
                "samples": len(outcomes),
                "outcomes": outcomes,
                "usage": usage,
                "mean_usd_upper": upper,
                "eligible": eligible,
            }
        )
    return trials


async def calibrate(spec, *, env_file, max_calls):
    if not isinstance(spec, dict):
        raise ValueError("Expected a calibration object")
    role = spec.get("role")
    if not isinstance(role, str) or role not in ROLES:
        raise ValueError("Expected a known RSI role")
    prices = tariffs(spec.get("model_tariffs"))
    cases, candidates = spec.get("cases"), spec.get("candidates")
    if (
        not isinstance(cases, list)
        or not cases
        or not isinstance(candidates, list)
        or not candidates
    ):
        raise ValueError("Supply calibration cases and candidates")
    strategy, repeats = search_policy(spec)
    quality = spec.get("min_accuracy", 1.0)
    ceiling = spec.get("max_mean_usd")
    if type(quality) not in (int, float) or not 0 <= quality <= 1:
        raise ValueError("min_accuracy must be between zero and one")
    if ceiling is not None and (
        type(ceiling) not in (int, float) or not math.isfinite(ceiling) or ceiling < 0
    ):
        raise ValueError("max_mean_usd must be finite and nonnegative")
    options = [call_parameters(c, None) for c in candidates]
    if any(c["model"] not in prices for c in options):
        raise ValueError("Every calibration deployment needs a tariff")
    if len({tuple(c.values()) for c in options}) != len(options):
        raise ValueError("Calibration candidates must be distinct")
    for case in cases:
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("payload"), dict)
            or not isinstance(case.get("checks"), list)
            or not case["checks"]
        ):
            raise ValueError("Each case needs a role payload and local expected checks")
        for check in case["checks"]:
            if (
                not isinstance(check, dict)
                or set(check) != {"path", "equals"}
                or not isinstance(check["path"], list)
                or any(
                    not isinstance(k, str) and not (type(k) is int and k >= 0)
                    for k in check["path"]
                )
            ):
                raise ValueError("Invalid local output check")
    tiers = effort_tiers(options, strategy)
    calls_per_profile = len(cases) * repeats
    if type(max_calls) is not int or max_calls < len(tiers[0]) * calls_per_profile:
        raise ValueError("Calibration exceeds max-calls")
    trials = []
    remaining = max_calls
    reason = "candidates_exhausted"
    for tier in tiers:
        needed = len(tier) * calls_per_profile
        if remaining < needed:
            reason = "insufficient_budget"
            break
        rows = await _measure_tier(role, cases, tier, repeats, prices, quality, ceiling, env_file)
        remaining -= needed
        trials.extend(rows)
        if strategy == "progressive" and any(t["eligible"] and t["correct"] == t["samples"] for t in rows):
            reason = "perfect_accuracy"
            break
    tested = [t["parameters"] for t in trials]
    eligible = [t for t in trials if t["eligible"]]
    if reason == "perfect_accuracy":
        eligible = [t for t in eligible if t["correct"] == t["samples"]]
    best = min(
        eligible,
        key=lambda t: (t["mean_usd_upper"], -t["correct"]),
        default=None,
    )
    selected = best["parameters"] if best else None
    return {
        "role": role,
        "strategy": strategy,
        "repeats": repeats,
        "stop_reason": reason,
        "untested": [p for tier in tiers for p in tier if p not in tested],
        "min_accuracy": quality,
        "max_mean_usd": ceiling,
        "trials": trials,
        "role_parameters": {role: selected} if selected else {},
        "model_tariffs": prices,
    }
