"""Routing and acting nodes. Deterministic by design: once the model has classified, the rest is plain code."""
from .state import CallState


def route(state: CallState) -> str:
    """Conditional edge. Emergencies go to the owner immediately; everything else becomes a booking summary."""
    level = state["classification"]["emergency_level"]
    return "notify_owner" if level == "emergency" else "booking_summary"


def notify_owner(state: CallState) -> dict:
    c = state["classification"]
    text = (
        f"EMERGENCY FLAG ({c['trade']}): {c['details']['problem']}"
        + (f" Location: {c['details']['location_hint']}." if c["details"].get("location_hint") else "")
        + " Caller is on the line. You decide the level."
    )
    return {"route": "notify_owner", "action": {"type": "owner_text", "text": text, "confidence": c["confidence"]}}


def booking_summary(state: CallState) -> dict:
    c = state["classification"]
    summary = {
        "type": "booking_summary",
        "trade": c["trade"],
        "intent": c["intent"],
        "problem": c["details"]["problem"],
        "preferred_time": c["details"].get("preferred_time"),
        "needs_callback_number": not c["details"].get("callback_number_given", False),
        "priority": "elevated" if c["emergency_level"] == "elevated" else "routine",
    }
    return {"route": "booking_summary", "action": summary}
