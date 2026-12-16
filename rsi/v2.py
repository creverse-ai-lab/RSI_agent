"""RSI v2: bounded phases of the v1 optimizer, with one verified change to its own selection code between phases.

Layer 1 is the v1 graph run on the development cases only. Layer 2 asks once for a changed selection function,
runs the function in force and the proposal through Layer 1 on independent tasks, from the same starting pipeline
and with equal request budgets, and replaces the function only when the held-back cases of those tasks improve and
none regresses. The comparison never starts another Layer 2. The proposed code runs only in the code-step sandbox;
grading, weights, budgets, benchmark data and this promotion rule are outside what it can reach. The final cases of
the task being optimized are evaluated once, after the last phase, by the unchanged v1 final stages.
"""
import tempfile
from copy import deepcopy
from pathlib import Path

from .model import request_reserve
from .sandbox import check_source
from .session import run_to_review
from .store import Store
from .trial import final_evaluation_cost
from .workflow import (DEFAULT_PATIENCE, DEFAULT_POLICY, QUALITY_SIGNALS, build_graph, comparison, digest, evaluate,
                       metrics, pair_checks, policy_choice, validate_manifest)

MAX_PHASES = 3
MAX_PHASE_ROUNDS = 5
# A phase that ended for one of these reasons left work a different selection function could still do.
CONTINUE = ("no_improvement", "round_limit")


def validate_v2(manifest, tasks, phases, rounds):
    if type(phases) is not int or not 1 <= phases <= MAX_PHASES:
        raise ValueError(f"phases must be between 1 and {MAX_PHASES}")
    if type(rounds) is not int or not 1 <= rounds <= MAX_PHASE_ROUNDS:
        raise ValueError(f"rounds per phase must be between 1 and {MAX_PHASE_ROUNDS}")

    def inputs(data):
        seen = set()
        for split in ("design", "dev", "final", "frozen_controls"):
            for case in data.get(split, []):
                seen.add(("input", digest(case["input"])))
                if "source_id" in case:
                    seen.add(("source", digest(case["source_id"])))
        return seen

    validate_manifest(manifest)
    names, own = [manifest["project"]], inputs(manifest)
    for task in tasks:
        validate_manifest(task)
        if task.get("pipeline") is None:
            raise ValueError("A benchmark task needs its own starting pipeline")
        if "spec_from" in task:
            raise ValueError("Benchmark tasks must derive their own evaluation criteria")
        identities = inputs(task)
        if task["project"] in names or identities & own:
            raise ValueError("Benchmark tasks must be independent of the optimized task and of each other")
        own.update(identities)
        names.append(task["project"])
    if any("joint_search" in data or "rsi_model_search" in data for data in (manifest, *tasks)):
        raise ValueError("v2 does not combine with joint_search or rsi_model_search")


def stop_reason(cp, rounds):
    last = cp["rounds"][-1] if cp["rounds"] else {}
    if cp.get("rubric_blocked") or cp.get("evidence_blocked") or cp.get("evaluator_issues"):
        return "held"
    if cp.get("stop_reason"):
        return "budget"
    if last.get("solved"):
        return "goal_reached"
    if cp.get("human_attention"):
        return "no_improvement"
    return "round_limit" if len(cp["rounds"]) >= rounds else "nothing_to_change"


async def _arm(task, graph, call, store, run_id, rounds, start):
    """Run just Layer 1 from a shared baseline, with independent checkpoints and memories."""
    await graph.ainvoke({"checkpoint": deepcopy(start)})
    cp = store.get(run_id)["checkpoint"]
    if stop_reason(cp, rounds) in ("held", "budget"):
        raise ValueError("benchmark evaluation was held or ran out of requests")
    return cp, await evaluate(call, cp["spec"], cp["pipeline"], task["final"])


async def _compare(task, current, proposed, bench_call, directory, rounds, patience):
    row = {"project": task["project"]}
    clients = {}
    try:
        path = Path(directory, digest(task["project"]))
        with Store(path / "proposed.sqlite") as store, Store(path / "current.sqlite") as control:
            call = clients["proposed"] = bench_call()
            run_id = store.begin(task["project"], task, {"selection": digest(proposed)})["id"]
            graph = build_graph(call, task, store, run_id, None, rounds, patience=patience,
                                select_policy=proposed, dev_only=True, weighted=True)
            # Share the actual starting outputs and rubric. Charge their cost to both search budgets.
            await graph.ainvoke({"checkpoint": {}}, interrupt_before=["swarm"])
            start = store.get(run_id)["checkpoint"]
            if start.get("phase") != "swarm":
                raise ValueError("benchmark baseline was not completed")
            other = clients["current"] = bench_call()
            if other.remaining != call.remaining:
                other.max_calls = call.remaining
            base_id = control.begin(task["project"], task, {"selection": digest(current)})["id"]
            base_graph = build_graph(other, task, control, base_id, None, rounds, patience=patience,
                                     select_policy=current, dev_only=True, weighted=True)
            trial_cp, trial = await _arm(task, graph, call, store, run_id, rounds, start)
            base_cp, base = await _arm(task, base_graph, other, control, base_id, rounds, start)
            result = comparison(base, trial)
            pairs = result["pairs"].values()
            if any("error" in rd.get("selection_policy", {}) for cp in (trial_cp, base_cp) for rd in cp["rounds"]):
                status = "selection_failed"
            elif any("delta" not in pair for pair in pairs):
                status = "incomplete"
            elif any(pair["delta"] < 0 or pair["new_violations"] or pair["readiness_regressed"] for pair in pairs):
                status = "regressed"
            elif not set(QUALITY_SIGNALS) & set(result["improvements"]):
                status = "tie"
            else:
                # A stochastic rerun cannot establish a policy gain if the policy never changed a decision.
                status = "unverified"
                for rd in trial_cp["rounds"]:
                    choice = rd.get("selection_policy")
                    if choice and await policy_choice(current, choice["offered"]) != choice["chosen"]:
                        if base_cp["pipeline"] != trial_cp["pipeline"]:
                            checks = await pair_checks(call, trial_cp["spec"], task["final"], base, trial)
                            if all(check["status"] == "stable" for check in checks.values()):
                                status = "improved"
                        break
            row.update(status=status, mean_gain=result["mean_gain"], improvements=result["improvements"],
                       **{name: {"pipeline": digest(cp["pipeline"]), "rounds": len(cp["rounds"]),
                                 "mean_score": metrics(runs)["mean_score"]}
                          for name, cp, runs in (("current", base_cp, base), ("proposed", trial_cp, trial))})
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        row.update(status="incomplete", reason=f"{type(error).__name__}: {error}")
    row["usage"] = {name: client.stats for name, client in clients.items() if hasattr(client, "stats")}
    return row


async def layer2(call, policy, phase, rounds_log, tasks, bench_call, rounds, patience, reserve):
    """One proposed change to the selection code. Returns its record; `to_version` is set only on adoption."""
    change = {"phase": phase["phase"], "from_version": policy["version"], "before_source": policy["source"]}
    evidence = [{"round": rd["round"], "improved": rd.get("improved", False), **rd["selection_policy"]}
                for rd in rounds_log if "selection_policy" in rd]
    if not evidence:
        return {**change, "status": "skipped", "reason": "No round offered the selection code a choice."}
    if not tasks:
        return {**change, "status": "skipped", "reason": "No independent benchmark task was supplied."}
    try:
        token = request_reserve.set(reserve)
        try:
            reply = await call("POLICY", {"source": policy["source"], "version": policy["version"],
                                          "evidence": evidence, "stop": phase["stop"]})
        finally:
            request_reserve.reset(token)
        if not isinstance(reply, dict) or not isinstance(reply.get("hypothesis"), str) or not reply["hypothesis"].strip():
            raise ValueError("POLICY must return a hypothesis and a source")
        source = reply.get("source")
        check_source(source, 1)
        change.update(hypothesis=reply["hypothesis"].strip(), after_source=source)
        if source.strip() == policy["source"].strip():
            return {**change, "status": "skipped", "reason": "The proposal keeps the current selection code."}
        for row in evidence:
            await policy_choice(source, row["offered"])
    except (ValueError, RuntimeError, OSError) as error:
        return {**change, "status": "rejected", "reason": f"Invalid proposal: {error}"}
    results = []
    with tempfile.TemporaryDirectory() as directory:
        for task in tasks:
            results.append(await _compare(task, policy["source"], source, bench_call, directory, rounds, patience))
            if results[-1]["status"] not in ("improved", "tie"):
                break
    change["benchmark"] = results
    statuses = [row["status"] for row in results]
    if len(results) < len(tasks) or statuses[-1] not in ("improved", "tie"):
        return {**change, "status": "rejected", "reason": f"{results[-1]['project']}: {statuses[-1]}"}
    if "improved" not in statuses:
        return {**change, "status": "rejected", "reason": "No benchmark task improved on its held-back cases."}
    return {**change, "status": "adopted", "to_version": policy["version"] + 1,
            "reason": "Held-back cases improved on " + ", ".join(
                row["project"] for row in results if row["status"] == "improved") + " and none regressed."}


async def run_v2(call, manifest, store, record, *, phases, rounds=MAX_PHASE_ROUNDS, tasks=(), bench_call=None,
                 patience=DEFAULT_PATIENCE, checkpointer=None):
    """Advance a v2 run to review. `bench_call()` returns a fresh model client with one arm's request budget."""
    validate_v2(manifest, tasks, phases, rounds)
    if tasks and phases > 1 and bench_call is None:
        raise ValueError("Benchmark tasks require a separate model client factory")
    run_id, cp = record["id"], record["checkpoint"]
    state = cp.get("v2") or {"stage": "layer1", "policy": {"version": 0, "source": DEFAULT_POLICY},
                             "phases": [], "changes": []}
    while state["stage"] != "final":
        if state["stage"] == "layer1":
            graph = build_graph(call, manifest, store, run_id, record["approved_pipeline"], rounds, patience=patience,
                                select_policy=state["policy"]["source"], dev_only=True, weighted=True)
            await graph.ainvoke({"checkpoint": {**cp, "v2": state}})
            cp = store.get(run_id)["checkpoint"]
            stop = stop_reason(cp, rounds)
            state["phases"].append({"phase": len(state["phases"]) + 1, "policy_version": state["policy"]["version"],
                                    "stop": stop, "rounds": len(cp["rounds"]),
                                    "dev_mean_score": metrics(cp["runs"])["mean_score"]})
            reserve = final_evaluation_cost(manifest, cp["spec"], cp["initial"], cp["pipeline"])
            if stop in CONTINUE and call.remaining <= reserve:
                state["phases"][-1]["stop"] = stop = "budget"
            state["stage"] = "layer2" if len(state["phases"]) < phases and stop in CONTINUE else "final"
        else:
            if state["stage"] == "testing_policy":
                # A previous process may already have paid for this trial. Never submit it twice.
                change = {"phase": len(state["phases"]), "from_version": state["policy"]["version"],
                          "status": "rejected", "reason": "Interrupted policy trial; retained the current version."}
            else:
                state["stage"] = "testing_policy"
                store.save(run_id, {**cp, "v2": state})
                reserve = final_evaluation_cost(manifest, cp["spec"], cp["initial"], cp["pipeline"])
                change = await layer2(call, state["policy"], state["phases"][-1], cp["rounds"], tasks, bench_call,
                                      rounds, patience, reserve)
            state["changes"].append(change)
            if change["status"] == "adopted":
                state["policy"] = {"version": change["to_version"], "source": change["after_source"]}
            # The next phase continues from the best pipeline with a fresh round count; its rounds stay on record.
            state["phases"][-1]["round_log"] = cp["rounds"]
            cp = {**{key: value for key, value in cp.items() if key != "human_attention"}, "rounds": [], "phase": "swarm"}
            state["stage"] = "layer1"
        cp = {**cp, "v2": state}
        store.save(run_id, cp)
    graph = build_graph(call, manifest, store, run_id, record["approved_pipeline"], rounds, checkpointer=checkpointer,
                        patience=patience)
    await run_to_review(graph, run_id, cp, persistent=checkpointer is not None)
    return store.get(run_id)
