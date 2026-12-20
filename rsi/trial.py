"""What the candidate stages (redesign, examples, step search) share: when one may run, what a trial
costs in requests, and how a trial pipeline is measured against the round's baseline."""
from contextvars import ContextVar

from .frozen_pool import grading_requests
from .history import iter_rounds
from .joint_search import llm_steps
from .model import BudgetExceeded, request_reserve
from .pipeline import fanouts, llm_calls, seen_fanout

# A one-element list the workflow sets around one case's subgraph: the requests that case sent.
case_requests = ContextVar("case_requests", default=None)
LOCKED = {"status": "skipped", "reason": "A held rubric or frozen diagnostic fixes the pipeline under study."}


def locked(cp):
    """A held rubric scope or a frozen diagnostic means the pipeline must not change this round."""
    return bool(cp.get("held_scopes") or cp["spec"].get("frozen_diagnostic"))


def has_selectable(cp):
    return any(arm["comparison"]["eligible"] for arm in cp["candidates"].values())


def case_cost(spec, pipeline, *, spare=0, floor=0, fanout=None):
    """Nominal requests for one case, including one repair attempt and a semantic grade.

    `fanout` gives an `each` step's request count by step id; without it such a step counts once."""
    steps = pipeline["steps"]
    fanout = fanout or {}
    retry = 0
    for index, writer in enumerate(steps):
        if gates := writer.get("revise_on_rejection"):
            last_gate = max(i for i, step in enumerate(steps) if step["id"] in gates)
            retry = sum(llm_calls(step, fanout.get(step["id"], 1)) for step in steps[index:last_gate + 1])
            break
    calls = sum(llm_calls(step, fanout.get(step["id"], 1)) for step in steps) if fanout else llm_steps(pipeline)
    return max(calls, floor) + retry + spare + int(spec.get("metric") == "semantic")


def final_reserve(manifest, per_case):
    """Requests kept back so the first and the last pipeline can both run on every final case."""
    return len(manifest["final"]) * 2 * per_case


def final_evaluation_cost(manifest, spec, initial, working, runs=(), *, compared=None):
    """Nominal TASK, single-grade and blind pair requests for final verification, and the grades of the labelled
    controls that follow it.

    An `each` step counts one request per element of its list on each final input (see `fanouts`); a list that
    depends on a model output counts as the largest fan-out the traces of `runs` showed. `compared` counts `working`
    as a pipeline other than `initial` (a candidate of its size) even when the two are equal."""
    seen = seen_fanout(runs)

    def cost(plan, case):
        each = any("each" in step for step in plan["steps"])
        return case_cost(spec, plan, fanout=fanouts(plan, case["input"], seen) if each else None)
    total = 0
    compared = initial != working if compared is None else compared
    for case in manifest["final"]:
        total += cost(initial, case)
        if compared:
            total += cost(working, case) + 2 * int(spec["metric"] == "semantic")
    return total + grading_requests(spec, manifest.get("frozen_controls", []))


def traced_runs(cp):
    """Every run of a checkpoint whose trace can show how long a list was: the development runs, the candidates and
    probes of this and earlier rounds, and the design runs."""
    yield from cp.get("runs", {}).values()
    yield from cp.get("initial_dev", {}).values()
    rounds = list(iter_rounds(cp))
    for arms in [cp.get("candidates") or {}, *(rd.get("candidates") or {} for rd in rounds)]:
        for arm in arms.values():
            yield from arm.get("runs", {}).values()
    for row in [*cp.get("cases", []), *(row for rd in rounds for row in rd.get("cases", []))]:
        if isinstance(row.get("probe"), dict):
            yield row["probe"]
    yield from ((cp.get("design_runs") or {}).get("runs") or {}).values()


def fanout_shortfalls(manifest, plan, runs, seen):
    """Release reasons for the `each` lists of final cases that were longer than the final-evaluation reserve counted.
    A list a model writes is known only once it ran."""
    reasons = []
    for case in manifest["final"]:
        run = runs.get(case["id"], {})
        counted = fanouts(plan, case["input"], seen)
        needed = {row["id"]: row["calls"] for row in run.get("trace", [])
                  if row.get("op") == "llm" and "each" in row and "calls" in row}
        if "fanout" in run:
            needed[run["fanout"]["step"]] = run["fanout"]["needed"]
        reasons.extend(f"final/{case['id']}: each 단계 {step}의 목록이 최종 평가 예약보다 길었습니다"
                       f"(예약 {counted[step]}건, 필요 {count}건)."
                       for step, count in needed.items() if step in counted and count > counted[step])
    return reasons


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
        if (count := case_requests.get()) is not None:
            count[0] += 1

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
