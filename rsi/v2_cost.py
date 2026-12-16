"""What v2 policy comparisons spend, and whether repeated comparisons of equal quality show a lower cost.

Without tariffs a cost is a number of requests, and tokens must not rise. With tariffs a cost is the USD range that
rsi.usage.cost_bounds gives the metered requests. A missing measurement or price leaves a comparison unverified; it is
never replaced by request or token counts.
"""
USAGE = {"attempts", "input_tokens", "output_tokens"}
PRICE = "estimated_cost_range_usd"  # AzureModel.stats has this key only when the client was given tariffs.


def _range(low, high):
    return {"min": round(low, 12), "max": round(high, 12)}


def _total(ranges):
    ranges = list(ranges)
    return _range(sum(r["min"] for r in ranges), sum(r["max"] for r in ranges)) if all(ranges) else None


def _spent(client, since=None):
    """Requests, tokens and, with tariffs, USD of one client, or None when the metering is incomplete."""
    stats = getattr(client, "stats", None)
    if not stats or stats.get("attempts_without_usage", 1) or not USAGE <= stats.keys():
        return None
    now = {"requests": stats["attempts"], "tokens": stats["input_tokens"] + stats["output_tokens"]}
    spent = {key: value - since[key] for key, value in now.items()} if since else now
    if PRICE in stats:
        usd, before = stats[PRICE], since["usd"] if since else {"min": 0, "max": 0}
        # Each request adds its own range, so the range of a segment is the difference of both ends.
        spent["usd"] = _range(usd["min"] - before["min"], usd["max"] - before["max"]) if usd and before else None
    return spent


def _actual_usage(stats):
    """Everything the clients really sent. Without complete metering the counts are lower bounds and USD is unknown."""
    known = [row for row in stats if row and USAGE <= row.keys()]
    missing = sum(row.get("attempts_without_usage", row["attempts"]) for row in known)
    complete = len(known) == len(stats) and not missing
    usd = {"usd": _total(row.get(PRICE) for row in known) if complete else None} if any(PRICE in row for row in known) else {}
    return {"requests": sum(row["attempts"] for row in known),
            "tokens": sum(row["input_tokens"] + row["output_tokens"] for row in known),
            "requests_without_usage": missing, "complete": complete, **usd}


def cost_saving(runs):
    """Judge repeated comparisons of equal quality. Each run holds the benchmark rows of one repetition."""
    arms = ("current", "proposed")
    if any(not (row.get("cost") or {}).get(arm) for rows in runs for row in rows for arm in arms):
        return {"saved": None, "reason": "Request or token metering is incomplete."}
    total = {arm: {unit: [sum(row["cost"][arm][unit] for row in rows) for rows in runs]
                   for unit in ("requests", "tokens")} for arm in arms}
    if any("usd" in row["cost"][arm] for rows in runs for row in rows for arm in arms):
        return _usd_saving(runs, total)
    before, after = total["current"]["requests"], total["proposed"]["requests"]
    # The smallest saving any pairing of repetitions could show, against how far repetitions differ by themselves.
    reduction = min(before) - max(after)
    variation = max(max(before) - min(before), max(after) - min(after))
    tokens = all(b <= a for a, b in zip(total["current"]["tokens"], total["proposed"]["tokens"]))
    return {"saved": reduction > variation and tokens, "reduction": reduction, "variation": variation,
            "tokens_not_higher": tokens, "totals": total}


def _usd_saving(runs, total):
    """The same judgment in USD, with every unknown cache share counted against the saving."""
    for arm, units in total.items():
        units["usd"] = [_total(row["cost"][arm].get("usd") for row in rows) for rows in runs]
    if any(cost is None for units in total.values() for cost in units["usd"]):
        return {"saved": None, "unit": "usd", "reason": "The USD cost of a compared request is unknown.", "totals": total}

    def judge(low, high):
        """`low` and `high` name the range ends to use as the lower and the higher price of every repetition."""
        before, after = total["current"]["usd"], total["proposed"]["usd"]
        reduction = min(r[low] for r in before) - max(r[high] for r in after)
        variation = max(max(r[high] for r in costs) - min(r[low] for r in costs) for costs in (before, after))
        return round(reduction, 12), round(max(variation, 0), 12)

    reduction, variation = judge("min", "max")
    verdict = {"saved": reduction > variation, "unit": "usd", "reduction": reduction, "variation": variation, "totals": total}
    best, least = judge("max", "min")
    if not verdict["saved"] and best > least:
        verdict.update(saved=None, reason="The USD cost is known only as a range, which does not settle the saving.")
    return verdict


def _meta_usage(change):
    """What the comparisons of one change really spent, with the cost repetitions apart."""
    def total(rows):
        parts = [row["cost"]["total"] for row in rows]
        usd = {"usd": _total(part.get("usd") for part in parts)} if any("usd" in part for part in parts) else {}
        return {**{key: sum(part[key] for part in parts) for key in ("requests", "tokens", "requests_without_usage")},
                "complete": all(part["complete"] for part in parts), **usd}

    repeats = [row for rows in change.get("cost_runs", []) for row in rows]
    return {"comparison": total(change["benchmark"]), "repeats": total(repeats), "total": total([*change["benchmark"], *repeats])}
