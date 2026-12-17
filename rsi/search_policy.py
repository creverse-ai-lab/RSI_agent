"""Search settings shared by role calibration and the RSI optimizer."""

from itertools import groupby
from operator import itemgetter


EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh")
# A profile counts as cheaper only when its list price is at least this fraction lower.
MIN_COST_SAVING = 0.05


def search_policy(raw):
    strategy = raw.get("strategy", "progressive")
    if strategy not in ("progressive", "exhaustive"):
        raise ValueError("strategy must be progressive or exhaustive")
    minimum = 2 if strategy == "progressive" else 1
    repeats = raw.get("repeats", minimum)
    if type(repeats) is not int or repeats < minimum:
        raise ValueError(f"{strategy} search requires repeats >= {minimum}")
    return strategy, repeats


def effort_tiers(profiles, strategy):
    """Group validated profiles from lowest effort up, preserving order within a tier."""
    if strategy == "exhaustive":
        return [profiles]
    effort = itemgetter("reasoning_effort")
    ordered = sorted(profiles, key=lambda profile: EFFORT_ORDER.index(effort(profile)))
    return [list(tier) for _, tier in groupby(ordered, key=effort)]
