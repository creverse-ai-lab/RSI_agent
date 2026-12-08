"""What the candidate stages (redesign, examples, step search) share: when one may run, what a trial
costs in requests, and how a trial pipeline is measured against the round's baseline."""
from .joint_search import llm_steps

LOCKED = {"status": "skipped", "reason": "A held rubric or frozen diagnostic fixes the pipeline under study."}


def locked(cp):
    """A held rubric scope or a frozen diagnostic means the pipeline must not change this round."""
    return bool(cp.get("held_scopes") or cp["spec"].get("frozen_diagnostic"))


def has_selectable(cp):
    return any(arm["comparison"]["eligible"] for arm in cp["candidates"].values())


def case_cost(spec, pipeline, *, spare=0, floor=0):
    """Requests one case costs: model steps (at least `floor`, plus `spare` for steps a trial may add) and a semantic grade."""
    return max(llm_steps(pipeline), floor) + spare + int(spec.get("metric") == "semantic")


def final_reserve(manifest, per_case):
    """Requests kept back so the first and the last pipeline can both run on every final case."""
    return len(manifest["final"]) * 2 * per_case


def left(call, default=None):
    """Remaining requests, or `default` for a caller without a budget."""
    remaining = getattr(call, "remaining", None)
    return remaining if isinstance(remaining, int) else default


async def measure(call, spec, plan, cases, base, evaluate, comparison):
    """Run a trial pipeline on the cases. Returns (arm, "eligible" | "not_eligible")."""
    runs = await evaluate(call, spec, plan, cases)
    arm = {"pipeline": plan, "runs": runs, "comparison": comparison(base, runs)}
    return arm, "eligible" if arm["comparison"]["eligible"] else "not_eligible"
