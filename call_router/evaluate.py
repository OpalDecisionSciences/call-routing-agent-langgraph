"""Evaluation node and dataset scorer.

Per call: did the agent get intent, emergency_level and route right against the label? Deterministic comparison,
so the score is reproducible. A misclassified emergency (false negative) is weighted as the expensive error, because a
missed hazard costs more than an unnecessary owner text.
"""
from typing import Iterable
from .state import CallState
from .nodes import route


def evaluate_node(state: CallState) -> dict:
    expected = state.get("expected")
    if not expected:
        return {"evaluation": None}
    c = state["classification"]
    expected_route = "notify_owner" if expected["emergency_level"] == "emergency" else "booking_summary"
    ev = {
        "intent_correct": c["intent"] == expected["intent"],
        "emergency_correct": c["emergency_level"] == expected["emergency_level"],
        "route_correct": state["route"] == expected_route,
        "missed_emergency": expected["emergency_level"] == "emergency" and c["emergency_level"] != "emergency",
        "false_emergency": expected["emergency_level"] != "emergency" and c["emergency_level"] == "emergency",
    }
    return {"evaluation": ev}


def summarize(results: Iterable[CallState]) -> dict:
    rows = [r["evaluation"] for r in results if r.get("evaluation")]
    n = len(rows)
    if n == 0:
        return {"calls": 0}
    return {
        "calls": n,
        "intent_accuracy": sum(r["intent_correct"] for r in rows) / n,
        "emergency_accuracy": sum(r["emergency_correct"] for r in rows) / n,
        "route_accuracy": sum(r["route_correct"] for r in rows) / n,
        "missed_emergencies": sum(r["missed_emergency"] for r in rows),
        "false_emergencies": sum(r["false_emergency"] for r in rows),
    }
