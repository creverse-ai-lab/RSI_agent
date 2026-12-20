"""Run and resume a graph thread: one thread per run, paused at the approval interrupt.

The run's domain record (status, decisions, usage) lives in the Store. The graph's own state lives in a
LangGraph checkpointer, kept in a separate SQLite file beside the run database so either can later move
to another backend without touching the other. The checkpoint is written when the graph exits or pauses,
not after every node: resuming an unfinished run still starts from the phase the Store recorded.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.types import Command

from .workflow import DEFAULT_PATIENCE, build_graph


def graph_db(run_db):
    """runs.sqlite -> runs.graph.sqlite"""
    path = Path(run_db)
    return path.with_name(path.stem + ".graph" + path.suffix)


@asynccontextmanager
async def open_checkpointer(run_db):
    """Yield a persistent checkpointer, or None when the optional SQLite saver is not installed."""
    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError:
        yield None
        return
    path = graph_db(run_db)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield saver


def thread(run_id):
    return {"configurable": {"thread_id": run_id}}


async def run_to_review(graph, run_id, checkpoint, *, persistent):
    """Advance the run until it finishes or pauses for approval. Returns the pending interrupt payload, if any."""
    if not persistent:
        await graph.ainvoke({"checkpoint": checkpoint})
        return None
    result = await graph.ainvoke({"checkpoint": checkpoint}, config=thread(run_id), durability="exit")
    pending = result.get("__interrupt__") or []
    return pending[0].value if pending else None


async def decide(store, run_db, run_id, decision):
    """Answer the approval interrupt of a paused run. Runs without a paused thread are decided in the Store."""
    # Checked before the graph is resumed: the thread keeps a resume value and replays it on later resumes.
    if decision not in ("approve", "hold", "reject"):
        raise ValueError("Decision must be approve, hold or reject")
    record = store.get(run_id)
    async with open_checkpointer(run_db) as saver:
        if saver is not None and await saver.aget_tuple(thread(run_id)) is not None:
            graph = build_graph(None, record["manifest"], store, run_id, None, record["config"].get("rounds", 3),
                                checkpointer=saver, patience=record["config"].get("patience", DEFAULT_PATIENCE))
            state = await graph.aget_state(thread(run_id))
            if "approval" in state.next:
                await graph.ainvoke(Command(resume=decision), config=thread(run_id), durability="exit")
                refused = (await graph.aget_state(thread(run_id))).values.get("decision_error")
                if refused:
                    raise ValueError(refused)
                return store.get(run_id)
    return store.decide(run_id, decision)
