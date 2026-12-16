"""The per-case experiment as a LangGraph subgraph.

    diagnose -> plan -> route -> repair -> finish
                           \\_______________/   (no repair was queued)

Each node is one stage of rsi.cases. A node that raises records the failure on the case result and jumps
to finish, so a case always returns its findings and dispositions. The parent graph starts one instance
per development case with Send and collects the results.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .cases import (actionable_items, case_failure, note_gaps, stage_diagnose, stage_finish, stage_plan,
                    stage_repair, stage_route)


class CaseState(TypedDict, total=False):
    # Inputs for this case and round.
    spec: dict
    case: dict
    base: dict
    baseline_run: dict
    history: list
    remaining: int
    case_facts: dict | None
    fact_extraction_error: str | None
    experience: list
    regression_checks: list
    planning_policy: str | None
    step_rewards: dict | None
    # Working state.
    result: dict
    routing: dict
    actionable_ids: list
    aligned: list
    plans: dict
    guards: dict
    failed: bool


def build_case_graph(call, run_pipeline, experience_limit=6):
    def guarded(stage):
        async def node(state):
            try:
                return await stage(state)
            except Exception as error:  # noqa: BLE001 - one failed call must not lose the case's record.
                case_failure(state["result"], error)
                return {"result": state["result"], "failed": True}
        node.__name__ = stage.__name__
        return node

    async def diagnose(state):
        result = state["result"]
        routing, ids = await stage_diagnose(
            call, state["spec"], state["case"], state["base"], state["baseline_run"], state["history"],
            state.get("remaining"), result, case_facts=state.get("case_facts"),
            fact_extraction_error=state.get("fact_extraction_error"), experience=state.get("experience") or (),
            experience_limit=experience_limit, step_rewards=state.get("step_rewards"),
            regression_checks=state.get("regression_checks") or ())
        return {"result": result, "routing": routing, "actionable_ids": ids}

    async def plan(state):
        result = state["result"]
        aligned = await stage_plan(call, state["spec"], state["case"], state["base"], state["baseline_run"], result)
        actionable = [i["id"] for i in result["items"] if i["validity"]["status"] == "confirmed"
                      and i["feasibility"]["status"] == "possible"]
        return {"result": result, "aligned": aligned, "actionable_ids": actionable}

    async def route(state):
        result = state["result"]
        # The router reads the plans the previous node attached to these same findings.
        routing = {**state["routing"], "checklist": result["items"]}
        plans, guards = await stage_route(
            call, state["spec"], state["case"], state["base"], state["baseline_run"], run_pipeline, routing, result,
            actionable_items(result, state.get("actionable_ids", [])), state["aligned"])
        return {"result": result, "plans": plans, "guards": guards}

    async def repair(state):
        result = state["result"]
        await stage_repair(call, state["spec"], state["case"], state["base"], state["baseline_run"], run_pipeline,
                           state["history"], result, state["plans"], state["guards"], state.get("experience") or (),
                           regression_checks=state.get("regression_checks") or (),
                           planning_policy=state.get("planning_policy"))
        return {"result": result}

    async def finish(state):
        result = state["result"]
        if not state.get("failed"):
            note_gaps(result)
        await stage_finish(call, state["spec"], state["case"], state["baseline_run"], result,
                           actionable_items(result, state.get("actionable_ids", [])),
                           case_facts=state.get("case_facts"), remaining=state.get("remaining"))
        return {"result": result}

    def after(following):
        return lambda state: "finish" if state.get("failed") else following

    graph = StateGraph(CaseState)
    for stage in (diagnose, plan, route, repair):
        graph.add_node(stage.__name__, guarded(stage))
    graph.add_node("finish", finish)
    graph.add_edge(START, "diagnose")
    graph.add_conditional_edges("diagnose", after("plan"), ["plan", "finish"])
    graph.add_conditional_edges("plan", after("route"), ["route", "finish"])
    graph.add_conditional_edges("route", lambda state: "repair" if not state.get("failed") and state.get("plans")
                                else "finish", ["repair", "finish"])
    graph.add_edge("repair", "finish")
    graph.add_edge("finish", END)
    # A case is never resumed halfway: the parent reruns the whole round, so nothing is checkpointed here.
    return graph.compile(checkpointer=False)
