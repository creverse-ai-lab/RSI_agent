"""Number the development rounds of a whole run. Each v2 phase restarts its own round numbers at 1."""


def _archived(checkpoint):
    """The v2 phases whose rounds were moved to their record. The current phase keeps its rounds in `rounds`."""
    return [row for row in (checkpoint.get("v2") or {}).get("phases", []) if "round_log" in row]


def round_offset(checkpoint):
    """How many rounds of earlier phases precede the first entry of checkpoint["rounds"]. Zero in v1."""
    return sum(len(row["round_log"]) for row in _archived(checkpoint))


def current_phase(checkpoint):
    """The v2 phase that checkpoint["rounds"] belongs to, or None in v1."""
    if "v2" not in checkpoint:
        return None
    return max((row["phase"] for row in _archived(checkpoint)), default=0) + 1


def iter_rounds(checkpoint):
    """Every round in order. A v2 round is a copy with its run-wide number, its phase and its number in that phase."""
    if "v2" not in checkpoint:
        yield from checkpoint.get("rounds", [])
        return
    number = 0
    logs = [(row["phase"], row["round_log"]) for row in _archived(checkpoint)]
    for phase, rounds in [*logs, (current_phase(checkpoint), checkpoint.get("rounds", []))]:
        for row in rounds:
            number += 1
            yield {**row, "round": number, "phase": phase, "phase_round": row["round"]}
