"""RSI v2: bounded phases of the v1 optimizer, with at most one verified change to its own code between phases.

Layer 1 is the v1 graph run on the development cases only. Layer 2 reads what every development round decided,
asks once for a changed version of one policy module (composition, planning or selection) and replays the recorded
decisions with it. If a cited decision changes, the code in force and the proposal each run Layer 1 on independent
tasks, from the same starting pipeline and with equal request budgets. The module is replaced only when the held-back
cases of those tasks improve through a changed decision and none regresses, or when repeated comparisons show equal
quality at a lower cost. The comparison never starts another Layer 2. The proposed code runs only in the code-step
sandbox; grading, weights, audits, protected paths, budgets, benchmark data and this promotion rule are outside what
it can reach. The final cases of the task being optimized are evaluated once, after the last phase, by the unchanged
v1 final stages.
"""
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .cases import PLANNING_POLICY, planning_order
from .composition import AUDITS, COMPOSITION_POLICY, composition_choice
from .model import request_reserve
from .sandbox import CodeStepError, check_source
from .session import run_to_review
from .store import Store
from .trial import final_evaluation_cost
from .workflow import (DEFAULT_PATIENCE, DEFAULT_POLICY, QUALITY_SIGNALS, build_graph, comparison, digest, evaluate,
                       metrics, pair_checks, policy_choice, validate_manifest)

MAX_PHASES = 3
MAX_PHASE_ROUNDS = 5
# Extra repetitions of the whole comparison that a claim of equal quality at lower cost may spend. One repetition
# cannot show how much the request count varies by itself.
COST_REPEATS = (0, 2, 3)
# A phase that ended for one of these reasons left work a different policy could still do.
CONTINUE = ("no_improvement", "round_limit")
# The replaceable modules: the starting code, and the check every answer passes where it is used and on replay.
MODULES = {"composition": (COMPOSITION_POLICY, composition_choice), "planning": (PLANNING_POLICY, planning_order),
           "selection": (DEFAULT_POLICY, policy_choice)}
MAX_INCIDENTS = 12  # per module, in one proposal request
REASONS = ("hypothesis", "expected_effect", "regression_risk", "falsifier")


def validate_v2(manifest, tasks, phases, rounds, cost_repeats=0):
    if type(phases) is not int or not 1 <= phases <= MAX_PHASES:
        raise ValueError(f"phases must be between 1 and {MAX_PHASES}")
    if type(rounds) is not int or not 1 <= rounds <= MAX_PHASE_ROUNDS:
        raise ValueError(f"rounds per phase must be between 1 and {MAX_PHASE_ROUNDS}")
    if type(cost_repeats) is not int or cost_repeats not in COST_REPEATS:
        raise ValueError(f"cost repeats must be one of {COST_REPEATS}")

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


def _sources(policies):
    return {name: row["source"] for name, row in policies.items()}


def _alternatives(module, record):
    """Other decisions the same input allowed. Without one, the recorded decision says nothing about the code."""
    offered, chosen = record["offered"], record["chosen"]
    if module == "selection":
        return [row["id"] for row in offered if row["id"] != chosen]
    if module == "composition":
        return [{"repairs": chosen["repairs"], "audit": audit} for audit in AUDITS if audit != chosen["audit"]]
    after = {row["id"]: row["after"] for row in offered}
    return [[*chosen[:i], second, first, *chosen[i + 2:]] for i, (first, second) in enumerate(zip(chosen, chosen[1:]))
            if first not in after[second]]


def _decision(module, offered, chosen):
    """Drop a difference that cannot matter: the order of repairs that do not conflict with each other."""
    if module != "composition":
        return chosen
    repairs = chosen["repairs"]
    if any(row["id"] in repairs and set(row["conflicts_with"]) & set(repairs) for row in offered):
        return chosen
    return {**chosen, "repairs": sorted(repairs)}


def decisions(phase, rounds):
    """Every recorded policy decision of a phase with what followed it, by module.

    Only code-derived values leave this function: no case text, model commentary, case ID or step ID. A failure that
    came from a lost request or an unsettled grade is marked uncertain, so no change can be argued from it.
    """
    found = {name: [] for name in MODULES}

    def add(module, where, record, outcome, uncertain=False):
        found[module].append({
            "id": f"phase{phase}.{where}.{module}", "offered": record["offered"], "chosen": record["chosen"],
            "alternatives": _alternatives(module, record), "outcome": outcome, "uncertain": bool(uncertain),
            **({"policy_failed": True} if "error" in record else {})})

    for rd in rounds:
        number = rd["round"]
        for index, case in enumerate(rd["cases"], 1):
            if "planning_policy" not in case:
                continue
            steps = case.get("repair_steps", [])
            rows = []
            for step in steps:
                failure = step.get("failure", {})
                writer = failure.get("previous_writer", {}).get("item_id")
                rows.append({"id": step["id"], "outcome": step["outcome"], "stage": step.get("stage"),
                             **({"conflicts_with_earlier": writer} if writer else {})})
            add("planning", f"r{number}c{index}", case["planning_policy"],
                {"repairs": rows, "candidate": case.get("candidate") is not None},
                any(step.get("incomplete") for step in steps))
        report = rd.get("composition") or {}
        if "policy" in report:
            audits = report.get("audits", {})
            names = {key: name for name, key in report["policy"]["sources"].items()}
            add("composition", f"r{number}", report["policy"], {
                "status": report["status"], "merged": [names[key] for key in report.get("sources", [])],
                "audits": [{"id": names[key], "passed": audit["passed"],
                            "items": dict(Counter(row["status"] for row in audit.get("items", {}).values())),
                            "side_effects": len(audit.get("side_effects", [])),
                            "protected_paths_changed": dict(Counter(
                                row["source"] for row in audit.get("preservation_checks", []) if not row["passed"])),
                            **({"release": audit["preservation_release"]["status"]}
                               if "preservation_release" in audit else {})} for key, audit in audits.items()]},
                # A failed review is evidence only if the whole audit completed.
                report["status"] == "withheld" and (set(audits) != set(report.get("sources", []))
                                                    or all(audit["passed"] for audit in audits.values())))
        if "selection_policy" in rd:
            add("selection", f"r{number}", rd["selection_policy"], {"improved": rd.get("improved", False)},
                rd["selected"] is None)
    return found


def observe(rounds):
    """Counts for each development round, whether or not it had anything to select."""
    out = []
    for rd in rounds:
        items = [item for case in rd["cases"] for item in case.get("items", [])]
        arms = list(rd["candidates"].values())
        compared = [arm["comparison"] for arm in arms]
        spent = [metrics(arm["runs"]) for arm in arms]
        selected = rd.get("selected")
        out.append({
            "round": rd["round"], "routes": dict(Counter(case["route"] for case in rd["cases"])),
            "findings": {"total": len(items),
                         "confirmed": sum(i.get("validity", {}).get("status") == "confirmed" for i in items),
                         "feasible": sum(i.get("feasibility", {}).get("status") == "possible" for i in items)},
            "plan_reviews": dict(Counter(i["plan_review"]["status"] for i in items if "plan_review" in i)),
            "repairs": dict(Counter(f"{step['outcome']}/{step.get('stage')}" for case in rd["cases"]
                                    for step in case.get("repair_steps", []))),
            "composition": (rd.get("composition") or {}).get("status"),
            "candidates": {"measured": len(arms), "eligible": sum(c["eligible"] for c in compared),
                           "withheld": sum("withheld" in c for c in compared),
                           "regressed": sum(any(p.get("delta", 0) < 0 or p.get("new_violations") or
                                                p.get("readiness_regressed") for p in c["pairs"].values())
                                            for c in compared),
                           "unscored": sum(any("delta" not in p for p in c["pairs"].values()) for c in compared)},
            "selected": "withheld" if selected is None else
                        "kept" if selected == rd.get("exploration_baseline") else "changed",
            "improved": rd.get("improved", False),
            "trial_cost": {"task_calls": sum(m["task_calls"] for m in spent),
                           "tokens": sum(m["input_tokens"] + m["output_tokens"] for m in spent)}})
    return out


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



def _spent(client, since=None):
    """Requests and tokens of one arm after its shared baseline, or None when the metering is incomplete."""
    stats = getattr(client, "stats", None)
    if not stats or stats.get("attempts_without_usage", 1) or not {"attempts", "input_tokens", "output_tokens"} <= stats.keys():
        return None
    now = {"requests": stats["attempts"], "tokens": stats["input_tokens"] + stats["output_tokens"]}
    return {key: value - since[key] for key, value in now.items()} if since else now


async def _compare(task, module, current, proposed, bench_call, directory, rounds, patience):
    """Run one independent task under both versions of `module`; every other module is the same in both arms."""
    row = {"project": task["project"]}
    clients = {}
    try:
        path = Path(directory, digest(task["project"]))
        with Store(path / "proposed.sqlite") as store, Store(path / "current.sqlite") as control:
            call = clients["proposed"] = bench_call()
            run_id = store.begin(task["project"], task, {"policies": digest(proposed)})["id"]
            graph = build_graph(call, task, store, run_id, None, rounds, patience=patience,
                                policies=proposed, dev_only=True, weighted=True)
            # Share the actual starting outputs and rubric. Charge their cost to both search budgets.
            await graph.ainvoke({"checkpoint": {}}, interrupt_before=["swarm"])
            start = store.get(run_id)["checkpoint"]
            if start.get("phase") != "swarm":
                raise ValueError("benchmark baseline was not completed")
            shared = _spent(call)
            other = clients["current"] = bench_call()
            if other.remaining != call.remaining:
                other.max_calls = call.remaining
            base_id = control.begin(task["project"], task, {"policies": digest(current)})["id"]
            base_graph = build_graph(other, task, control, base_id, None, rounds, patience=patience,
                                     policies=current, dev_only=True, weighted=True)
            trial_cp, trial = await _arm(task, graph, call, store, run_id, rounds, start)
            base_cp, base = await _arm(task, base_graph, other, control, base_id, rounds, start)
            cost = {"proposed": _spent(call, shared) if shared else None, "current": _spent(other)}
            result = comparison(base, trial)
            pairs = result["pairs"].values()
            proposed_log, current_log = (decisions(1, cp["rounds"]) for cp in (trial_cp, base_cp))
            made, held = proposed_log[module], current_log[module]
            # Fallbacks and interrupted audits in either arm can make the other version look better.
            logged = [d for log in (proposed_log, current_log) for entries in log.values() for d in entries]
            failed = any("policy_failed" in d for d in logged)
            incomplete = any(d["uncertain"] for d in logged)
            # A stochastic rerun cannot establish a gain if the new code never decided differently on the same input.
            choose = MODULES[module][1]
            changed = 0
            if not failed and not incomplete:
                for decision in made:
                    offered = decision["offered"]
                    changed += (_decision(module, offered, await choose(current[module], offered))
                                != _decision(module, offered, decision["chosen"]))
            row["decisions"] = {"module": module, "current": len(held), "proposed": len(made), "changed": changed}
            if failed:
                status = "policy_failed"
            elif incomplete or any("delta" not in pair for pair in pairs):
                status = "incomplete"
            elif any(pair["delta"] < 0 or pair["new_violations"] or pair["readiness_regressed"] for pair in pairs):
                status = "regressed"
            elif not set(QUALITY_SIGNALS) & set(result["improvements"]):
                status = "tie"
            else:
                status = "unverified"
                if changed and base_cp["pipeline"] != trial_cp["pipeline"]:
                    checks = await pair_checks(call, trial_cp["spec"], task["final"], base, trial)
                    if all(check["status"] == "stable" for check in checks.values()):
                        status = "improved"
            row.update(status=status, mean_gain=result["mean_gain"], improvements=result["improvements"],
                       cost=cost if all(cost.values()) else None,
                       **{name: {"pipeline": digest(cp["pipeline"]), "rounds": len(cp["rounds"]),
                                 "mean_score": metrics(runs)["mean_score"]}
                          for name, cp, runs in (("current", base_cp, base), ("proposed", trial_cp, trial))})
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        row.update(status="incomplete", reason=f"{type(error).__name__}: {error}")
    row["usage"] = {name: client.stats for name, client in clients.items() if hasattr(client, "stats")}
    return row


def cost_saving(runs):
    """Judge repeated comparisons of equal quality. Each run holds the benchmark rows of one repetition."""
    if any(not row.get("cost") for rows in runs for row in rows):
        return {"saved": None, "reason": "Request or token metering is incomplete."}
    total = {arm: {unit: [sum(row["cost"][arm][unit] for row in rows) for rows in runs]
                   for unit in ("requests", "tokens")} for arm in ("current", "proposed")}
    before, after = total["current"]["requests"], total["proposed"]["requests"]
    # The smallest saving any pairing of repetitions could show, against how far repetitions differ by themselves.
    reduction = min(before) - max(after)
    variation = max(max(before) - min(before), max(after) - min(after))
    tokens = all(b <= a for a, b in zip(total["current"]["tokens"], total["proposed"]["tokens"]))
    return {"saved": reduction > variation and tokens, "reduction": reduction, "variation": variation,
            "tokens_not_higher": tokens, "totals": total}


async def _benchmark(tasks, *options):
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for task in tasks:
            rows.append(await _compare(task, *options[:4], directory, *options[4:]))
            if rows[-1]["status"] not in ("improved", "tie"):
                break
    return rows


def _history(changes):
    """What earlier phases tried and measured, without benchmark names, cases or error text."""
    return [{"phase": row["phase"], "module": row.get("module", None if "outcome" in row else "selection"),
             "status": row["status"], **{key: row[key] for key in ("outcome", "hypothesis", "expected_effect", "falsifier") if key in row},
             "changed_decisions": sum(entry["changed"] for entry in row.get("replay", [])),
             "benchmark": [result["status"] for result in row.get("benchmark", [])]}
            for row in changes if "hypothesis" in row or "outcome" in row]


def _proposal(reply, citable, policies):
    """Check one reply against the evidence that was offered. Returns None for an abstention."""
    if not isinstance(reply, dict) or "module" not in reply:
        raise ValueError("POLICY must return a module")
    module = reply["module"]
    if module is None:
        return None
    if not isinstance(module, str) or module not in citable:
        raise ValueError("the module has no decision with a testable alternative")
    for field in REASONS:
        if not isinstance(reply.get(field), str) or not reply[field].strip():
            raise ValueError(f"POLICY must state {field}")
    cited, known = reply.get("incidents"), {row["id"] for row in citable[module]}
    if (not isinstance(cited, list) or not cited or not all(isinstance(key, str) for key in cited)
            or len(set(cited)) != len(cited) or not set(cited) <= known):
        raise ValueError(f"the cited incidents must be offered decisions of {module}")
    source = reply.get("source")
    check_source(source, 1)
    return {"module": module, "from_version": policies[module]["version"], "before_source": policies[module]["source"],
            "after_source": source, "incidents": cited, **{field: reply[field].strip() for field in REASONS}}


async def layer2(call, policies, phase, rounds_log, tasks, bench_call, rounds, patience, reserve, *, changes=(),
                 cost_repeats=0, save=lambda change: None):
    """At most one proposed change to one module. Returns its record; `to_version` is set only on adoption."""
    number = phase["phase"]
    found = decisions(number, rounds_log)
    citable = {name: rows for name, rows in ((name, [row for row in rows if row["alternatives"] and not row["uncertain"]])
                                             for name, rows in found.items()) if rows}
    change = {"phase": number, "diagnosis": {
        "rounds": observe(rounds_log), "decisions": {name: len(rows) for name, rows in found.items()},
        "testable": {name: len(rows) for name, rows in citable.items()}}}

    def close(status, outcome, reason, **extra):
        return {**change, "status": status, "outcome": outcome, "reason": reason, **extra}

    if not citable:
        return close("skipped", "no_evidence", "No module made a settled decision that had a testable alternative.")
    if not tasks:
        return close("skipped", "no_benchmark", "No independent benchmark task was supplied.")
    # The latest decisions describe the policy's remaining problems best.
    citable = {name: rows[-MAX_INCIDENTS:] for name, rows in citable.items()}
    token = request_reserve.set(reserve)
    try:
        reply = await call("POLICY", {
            "modules": {name: {"source": policies[name]["source"], "version": policies[name]["version"],
                               "incidents": [{k: v for k, v in row.items() if k != "uncertain"} for row in rows]}
                        for name, rows in citable.items()},
            "stop": phase["stop"], "rounds": change["diagnosis"]["rounds"], "history": _history(changes)})
    except (RuntimeError, OSError) as error:
        return close("skipped", "unavailable", f"The proposal request did not complete: {error}")
    except ValueError as error:
        return close("rejected", "invalid_proposal", f"Invalid proposal: {error}")
    finally:
        request_reserve.reset(token)
    try:
        proposal = _proposal(reply, citable, policies)
        if proposal is None:
            reason = reply.get("reason")
            return close("skipped", "abstained", reason.strip() if isinstance(reason, str) and reason.strip()
                         else "The optimizer proposed no change.")
        change.update(proposal)
        module, before, after = proposal["module"], proposal["before_source"], proposal["after_source"]
        tried = {row["after_source"].strip() for row in changes
                 if row.get("module", "selection") == module and "after_source" in row}
        if after.strip() == before.strip():
            return close("skipped", "unchanged", f"The proposal keeps the current {module} code.")
        if after.strip() in tried:
            return close("skipped", "repeated", f"This {module} code was already tried in an earlier phase.")
        # Replay the recorded inputs, not the recorded answers, under both versions.
        choose, replay = MODULES[module][1], []
        for incident in citable[module]:
            offered = incident["offered"]
            try:
                now = _decision(module, offered, await choose(before, offered))
            except CodeStepError:
                now = None
            new = _decision(module, offered, await choose(after, offered))
            replay.append({"incident": incident["id"], "cited": incident["id"] in proposal["incidents"],
                           "current": now, "proposed": new, "changed": new != now})
        change["replay"] = replay
    except (ValueError, OSError) as error:
        return close("rejected", "invalid_proposal", f"Invalid proposal: {error}")
    if not any(row["changed"] and row["cited"] for row in replay):
        return close("rejected", "decision_unchanged", "Replaying the cited decisions gave the same answers.")
    save(change)
    current = _sources(policies)
    options = (module, current, {**current, module: after}, bench_call, rounds, patience)
    results = change["benchmark"] = await _benchmark(tasks, *options)
    statuses = [row["status"] for row in results]
    if statuses[-1] not in ("improved", "tie"):
        return close("rejected", "benchmark_failed", f"{results[-1]['project']}: {statuses[-1]}")
    version = 1 + max([policies[module]["version"], *(row["to_version"] for row in changes
                       if row.get("module", "selection") == module and "to_version" in row)])
    if "improved" in statuses:
        return close("adopted", "quality_improved", "Held-back cases improved on " + ", ".join(
            row["project"] for row in results if row["status"] == "improved") + " and none regressed.", to_version=version)
    # Equal quality: a lower cost counts only if repeating the whole comparison confirms it.
    first = cost_saving([results])
    exercised = any(row["decisions"]["changed"] for row in results)
    if not exercised or first["saved"] is False:
        return close("rejected", "no_gain", "No benchmark task improved on its held-back cases or cost less.")
    if first["saved"] is None or not cost_repeats:
        return close("held", "cost_unverified", "Quality was equal. " + (
            first.get("reason") or "The lower cost needs repeated comparisons, and no repeat budget was given."))
    runs = [results]
    change["cost_runs"] = runs[1:]
    for _ in range(cost_repeats):
        rows = await _benchmark(tasks, *options)
        runs.append(rows)
        change["cost_runs"] = runs[1:]
        if rows[-1]["status"] == "incomplete":
            return close("held", "cost_unverified", "A repeated comparison was incomplete.")
        if rows[-1]["status"] not in ("improved", "tie") or not any(row["decisions"]["changed"] for row in rows):
            return close("rejected", "cost_not_repeated", "A repeated comparison did not keep quality through a changed decision.")
    verdict = change["cost"] = cost_saving(runs)
    if verdict["saved"] is None:
        return close("held", "cost_unverified", verdict["reason"])
    if not verdict["saved"]:
        return close("rejected", "cost_not_repeated", "The saving did not exceed the variation between repetitions.")
    return close("adopted", "cost_reduced", f"Equal quality with at least {verdict['reduction']} fewer requests in "
                 f"{len(runs)} comparisons.", to_version=version)


def _restore_state(saved):
    """Continue a checkpoint written when selection was the only replaceable module."""
    state = dict(saved or {"stage": "layer1", "phases": [], "changes": []})
    selection = state.pop("policy", None)
    if "policies" not in state:
        state["policies"] = {name: {"version": 0, "source": source} for name, (source, _) in MODULES.items()}
        if selection:
            state["policies"]["selection"] = selection
    return state


def _roll_back(state, rounds):
    """Return an adopted module to its previous version if its code failed on a real decision of this phase."""
    number = len(state["phases"])
    for module, rows in decisions(number, rounds).items():
        policy = state["policies"][module]
        origin = next((row for row in state["changes"] if row.get("module", "selection") == module
                       and row.get("to_version") == policy["version"]), None)
        if origin and any("policy_failed" in row for row in rows):
            state["policies"][module] = {"version": origin["from_version"], "source": origin["before_source"]}
            state["changes"].append({
                "phase": number, "module": module, "from_version": policy["version"], "status": "rolled_back",
                "outcome": "policy_failed", "restored_version": origin["from_version"],
                "reason": f"Version {policy['version']} of the {module} code failed during the phase."})


async def run_v2(call, manifest, store, record, *, phases, rounds=MAX_PHASE_ROUNDS, tasks=(), bench_call=None,
                 patience=DEFAULT_PATIENCE, checkpointer=None, cost_repeats=0):
    """Advance a v2 run to review. `bench_call()` returns a fresh model client with one arm's request budget."""
    validate_v2(manifest, tasks, phases, rounds, cost_repeats)
    if tasks and phases > 1 and bench_call is None:
        raise ValueError("Benchmark tasks require a separate model client factory")
    run_id, cp = record["id"], record["checkpoint"]
    state = _restore_state(cp.get("v2"))
    while state["stage"] != "final":
        if state["stage"] == "layer1":
            graph = build_graph(call, manifest, store, run_id, record["approved_pipeline"], rounds, patience=patience,
                                policies=_sources(state["policies"]), dev_only=True, weighted=True)
            await graph.ainvoke({"checkpoint": {**cp, "v2": state}})
            cp = store.get(run_id)["checkpoint"]
            stop = stop_reason(cp, rounds)
            state["phases"].append({"phase": len(state["phases"]) + 1,
                                    "policy_version": state["policies"]["selection"]["version"],  # v2.0 readers
                                    "policy_versions": {k: row["version"] for k, row in state["policies"].items()},
                                    "stop": stop, "rounds": len(cp["rounds"]), "remaining_requests": call.remaining,
                                    "dev_mean_score": metrics(cp["runs"])["mean_score"]})
            _roll_back(state, cp["rounds"])
            reserve = final_evaluation_cost(manifest, cp["spec"], cp["initial"], cp["pipeline"])
            if stop in CONTINUE and call.remaining <= reserve:
                state["phases"][-1]["stop"] = stop = "budget"
            state["stage"] = "layer2" if len(state["phases"]) < phases and stop in CONTINUE else "final"
        else:
            if state["stage"] == "testing_policy":
                # A previous process may already have paid for this trial. Never submit it twice.
                change = {"phase": len(state["phases"]), **state.get("pending_change", {}), "status": "rejected",
                          "outcome": "interrupted", "reason": "Interrupted policy trial; retained the current version."}
            else:
                def save(pending=None):
                    store.save(run_id, {**cp, "v2": {**state, **({"pending_change": pending} if pending else {})}})

                state["stage"] = "testing_policy"
                save()
                reserve = final_evaluation_cost(manifest, cp["spec"], cp["initial"], cp["pipeline"])
                change = await layer2(call, state["policies"], state["phases"][-1], cp["rounds"], tasks, bench_call,
                                      rounds, patience, reserve, changes=state["changes"], cost_repeats=cost_repeats,
                                      save=save)
            state.pop("pending_change", None)
            state["changes"].append(change)
            if change["status"] == "adopted":
                state["policies"][change["module"]] = {"version": change["to_version"], "source": change["after_source"]}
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
