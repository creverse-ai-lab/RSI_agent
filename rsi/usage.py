"""Report Azure token usage and price it only when the required quantities are known."""
from decimal import Decimal, InvalidOperation

from .history import current_phase, round_offset


def token_counts(usage, *, cache_minimum=1):
    def count(value):
        return value if type(value) is int and value >= 0 else None

    usage = usage if isinstance(usage, dict) else {}
    inputs = count(usage.get("input_tokens"))
    details = usage.get("input_tokens_details") or {}
    details = details if isinstance(details, dict) else {}
    cached = count(details.get("cached_tokens"))
    writes = count(details.get("cache_write_tokens"))
    if inputs is not None and inputs < cache_minimum:
        if cached is None:
            cached = 0
        if writes is None:
            writes = 0
    if inputs is None or (cached or 0) + (writes or 0) > inputs:
        cached = writes = None
    return inputs, cached, writes, count(usage.get("output_tokens"))


def reasoning_count(usage):
    """Return the observed subset of output tokens used for reasoning."""
    if not isinstance(usage, dict):
        return None
    details = usage.get("output_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    outputs = usage.get("output_tokens")
    if type(reasoning) is int and type(outputs) is int and 0 <= reasoning <= outputs:
        return reasoning
    return None


RATE_KEYS = ("uncached_input", "cached_input", "output")


def price_rates(values, cache_write=None):
    if values is None and cache_write is None:
        return None
    if values is None:
        raise ValueError("--cache-write-usd-per-million requires --usd-per-million")
    try:
        keys = RATE_KEYS
        prices = list(values)
        if cache_write is not None:
            keys = (*keys, "cache_write")
            prices.append(cache_write)
        rates = [Decimal(str(v)) for v in prices]
    except InvalidOperation as error:
        raise ValueError("Pricing requires three nonnegative finite USD rates per million tokens") from error
    if len(rates) != len(keys) or any(not r.is_finite() or r < 0 for r in rates):
        raise ValueError("Pricing requires three nonnegative finite USD rates per million tokens")
    # One text per value (10, 10.0 and 1e1 are one price): no exponent and no trailing fractional zeros.
    return dict(zip(keys, (format((rate + 0).normalize(), "f") for rate in rates)))


def usage_scope(checkpoint):
    """Where the next request of a run belongs. A v2 round also names its phase and its number in that phase."""
    phase, completed_rounds = checkpoint.get("phase"), len(checkpoint.get("rounds", []))
    if (checkpoint.get("v2") or {}).get("stage") in ("layer2", "testing_policy"):
        # The checkpoint still holds the stage at which Layer 1 stopped, which is the final one.
        return f"policy:{current_phase(checkpoint)}"
    if phase in ("rsi_model_search", "role_validation"):
        return phase
    # The criteria review and the regression checks come once, between specify and the first round.
    if phase in (None, "specify", "axis_review", "baseline", "learn_checks"):
        return "setup"
    if phase in ("finalize", "freeze_pool", "pool_select", "generate_controls", "score_controls",
                 "pool_audit", "review"):
        return "final"
    number = round_offset(checkpoint) + completed_rounds + 1
    if "v2" in checkpoint:
        return f"round:{number}:phase:{current_phase(checkpoint)}:{completed_rounds + 1}"
    return f"round:{number}"


def meta_requests(change):
    """How many benchmark requests a v2 change recorded, or None when it ran comparisons and kept no count."""
    rows = [*change.get("benchmark", []), *(row for rows in change.get("cost_runs", []) for row in rows)]
    if "meta_usage" in change:
        return change["meta_usage"]["total"]["requests"]
    if not rows:
        started = any(stage["stage"] == "benchmark" for stage in change.get("verification", []))
        return None if started and change.get("outcome") != "no_benchmark" else 0
    if not all(row.get("usage") for row in rows):
        return None
    return sum(stats["attempts"] for row in rows for stats in row["usage"].values())


def meter(
    inputs=None,
    cached=None,
    writes=None,
    outputs=None,
    reasoning=None,
    *,
    threshold=None,
):
    return {
        "attempts": 1,
        "long_context": threshold is not None
        and inputs is not None
        and inputs > threshold,
        "attempts_without_usage": int(inputs is None or outputs is None),
        "reasoning_tokens": reasoning or 0,
        "attempts_without_reasoning_breakdown": int(reasoning is None),
        "attempts_without_cache_breakdown": int(cached is None),
        "attempts_without_cache_write_breakdown": int(writes is None),
        "input_tokens": inputs or 0,
        "cached_input_tokens": cached or 0,
        "cache_write_tokens": writes or 0,
        "output_tokens": outputs or 0,
    }


def cost_bounds(rows, rates, *, measured=False):
    """The price range of these requests, or None when one is unmeasured or unpriced. With `measured`, the price of the
    tokens Azure reported: requests without usage are left out, not priced at zero, and an unpriced one still gives None."""
    if measured:
        rows = [r for r in rows if r["attempts"] > r["attempts_without_usage"]]
    elif any(r["attempts_without_usage"] for r in rows):
        return None
    if not rows and rates is None:
        return None
    low = high = Decimal(0)
    for row in rows:
        tariff = row.get("rates", rates)
        if tariff and row.get("long_context"):
            tariff = tariff.get("long_context")
        if not tariff:
            return None
        normal, read, output = (Decimal(tariff[k]) for k in RATE_KEYS)
        write = Decimal(tariff["cache_write"]) if "cache_write" in tariff else None
        cached, writes = row["cached_input_tokens"], row["cache_write_tokens"]
        if writes and write is None:
            return None
        known = cached * read + writes * (write or 0) + row["output_tokens"] * output
        remainder = row["input_tokens"] - cached - writes
        possible = [normal]
        if row["attempts_without_cache_breakdown"]:
            possible.append(read)
        if row["attempts_without_cache_write_breakdown"] and write is not None:
            possible.append(write)
        low += known + remainder * min(possible)
        high += known + remainder * max(possible)
    return {"min": float(low / 1_000_000), "max": float(high / 1_000_000)}


def list_cost(rows, rates):
    """The price with every input token at the uncached rate. Cache reads and writes vary between runs, so profiles
    are compared on this price, not on the measured one."""
    if not rows or any(r["attempts_without_usage"] for r in rows):
        return None
    total = Decimal(0)
    for row in rows:
        tariff = row.get("rates", rates)
        if tariff and row.get("long_context"):
            tariff = tariff.get("long_context")
        if not tariff:
            return None
        total += row["input_tokens"] * Decimal(tariff["uncached_input"]) + row["output_tokens"] * Decimal(tariff["output"])
    return float(total / 1_000_000)


def usage_totals(rows, rates):
    """Amounts count the tokens Azure returned. Missing responses are counted separately."""
    fields = ("attempts", "input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens",
              "attempts_without_usage", "attempts_without_cache_breakdown", "attempts_without_cache_write_breakdown")
    def exact(bounds):
        return bounds["min"] if bounds is not None and bounds["min"] == bounds["max"] else None
    bounds, measured = cost_bounds(rows, rates), cost_bounds(rows, rates, measured=True)
    # The measured cost leaves out the attempts_without_usage requests; the estimate stays unknown while any exists.
    return {**{key: sum(r[key] for r in rows) for key in fields},
            "reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in rows),
            "attempts_without_reasoning_breakdown": sum(
                r.get("attempts_without_reasoning_breakdown", r["attempts"]) for r in rows),
            "estimated_cost_usd": exact(bounds),
            "estimated_cost_range_usd": bounds,
            "measured_cost_usd": exact(measured),
            "measured_cost_range_usd": measured}
