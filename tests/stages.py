"""Test helpers for stages the package runs as separate graph nodes."""
from rsi.cases import stage_plan, stage_repair, stage_route


async def route_case(call, spec, case, base, baseline_run, history, run_pipeline, routing, result, actionable,
                     experience=()):
    """Plan, route and repair in sequence, as the case graph (rsi.case_graph) runs them without its failure handling."""
    aligned = await stage_plan(call, spec, case, base, baseline_run, result)
    plans, guards = await stage_route(call, spec, case, base, baseline_run, run_pipeline, routing, result,
                                      actionable, aligned)
    if plans:
        await stage_repair(call, spec, case, base, baseline_run, run_pipeline, history, result, plans, guards, experience)
