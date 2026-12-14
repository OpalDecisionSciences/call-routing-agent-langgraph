"""The graph.

    START -> classify -> (route) -> notify_owner   -> evaluate -> END
                                 -> booking_summary -> evaluate -> END

Checkpointing is on, so a run is resumable per thread and the state after every node can be inspected.
"""
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from .state import CallState
from .classify import ClassifyFn, make_classify_node
from .nodes import route, notify_owner, booking_summary
from .evaluate import evaluate_node


def build_graph(classify_fn: ClassifyFn, checkpointer=None):
    g = StateGraph(CallState)
    g.add_node("classify", make_classify_node(classify_fn))
    g.add_node("notify_owner", notify_owner)
    g.add_node("booking_summary", booking_summary)
    g.add_node("evaluate", evaluate_node)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route, {"notify_owner": "notify_owner", "booking_summary": "booking_summary"})
    g.add_edge("notify_owner", "evaluate")
    g.add_edge("booking_summary", "evaluate")
    g.add_edge("evaluate", END)

    return g.compile(checkpointer=checkpointer or InMemorySaver())


def run_call(graph, call: dict) -> CallState:
    """Run one call on its own thread so its checkpoints are separable."""
    config = {"configurable": {"thread_id": call["call_id"]}}
    state: CallState = {"call_id": call["call_id"], "transcript": call["transcript"]}
    if "expected" in call:
        state["expected"] = call["expected"]
    return graph.invoke(state, config=config)
