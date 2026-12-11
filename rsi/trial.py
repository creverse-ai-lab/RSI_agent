"""What the candidate stages (redesign, examples, step search) share: when one may run, what a trial
costs in requests, and how a trial pipeline is measured against the round's baseline."""
from .joint_search import llm_steps
from .model import BudgetExceeded, request_reserve
from .pipeline import llm_calls

LOCKED = {"status": "skipped", "reason": "A held rubric or frozen diagnostic fixes the pipeline under study."}


def locked(cp):
    """A held rubric scope or a frozen diagnostic means the pipeline must not change this round."""
    return bool(cp.get("held_scopes") or cp["spec"].get("frozen_diagnostic"))


def has_selectable(cp):
    return any(arm["comparison"]["eligible"] for arm in cp["candidates"].values())


def case_cost(spec, pipeline, *, spare=0, floor=0):
    """Nominal requests for one case, including one repair attempt and a semantic grade."""
    steps = pipeline["steps"]
    retry = 0
    for index, writer in enumerate(steps):
        if gates := writer.get("revise_on_rejection"):
            last_gate = max(i for i, step in enumerate(steps) if step["id"] in gates)
            retry = sum(llm_calls(step) for step in steps[index:last_gate + 1])
            break
    return max(llm_steps(pipeline), floor) + retry + spare + int(spec.get("metric") == "semantic")


def final_reserve(manifest, per_case):
    """Requests kept back so the first and the last pipeline can both run on every final case."""
    return len(manifest["final"]) * 2 * per_case


def final_evaluation_cost(manifest, spec, initial, working):
    """Nominal TASK, single-grade and blind pair requests for final verification."""
    per_case = case_cost(spec, initial)
    if initial != working:
        per_case += case_cost(spec, working) + 2 * int(spec["metric"] == "semantic")
    return len(manifest["final"]) * per_case


def left(call, default=None, *, reserve=0):
    """Requests available after honoring the larger of the stage and prospective finalist reserves."""
    if isinstance(call, ReservedCalls):
        return max(0, call.total_remaining - max(reserve, request_reserve.get()))
    remaining = getattr(call, "remaining", None)
    return max(0, remaining - reserve) if isinstance(remaining, int) else default


class ReservedCalls:
    """Expose only unreserved requests to exploration and respect explicit TASK profiles."""

    def __init__(self, call):
        self._call = call

    def __getattr__(self, name):
        return getattr(self._call, name)

    @property
    def total_remaining(self):
        return self._call.remaining

    @property
    def remaining(self):
        return left(self)

    def _check(self):
        if self.remaining <= 0:
            raise BudgetExceeded("No requests remain for exploration after reserving final evaluation")

    async def __call__(self, role, payload):
        self._check()
        return await self._call(role, payload)

    async def task_with_parameters(self, payload, parameters):
        self._check()
        return await self._call.task_with_parameters(payload, parameters)


async def measure(call, spec, plan, cases, base, evaluate, comparison):
    """Run a trial pipeline on the cases. Returns (arm, "eligible" | "not_eligible")."""
    runs = await evaluate(call, spec, plan, cases)
    arm = {"pipeline": plan, "runs": runs, "comparison": comparison(base, runs)}
    return arm, "eligible" if arm["comparison"]["eligible"] else "not_eligible"
