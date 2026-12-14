from call_router.nodes import route, notify_owner, booking_summary


def _state(level, **details):
    return {"classification": {"intent": "new_job", "emergency_level": level, "trade": "plumbing",
                               "details": {"problem": "p", **details}, "confidence": 0.8}}


def test_emergency_routes_to_owner():
    assert route(_state("emergency")) == "notify_owner"


def test_elevated_and_none_route_to_booking():
    assert route(_state("elevated")) == "booking_summary"
    assert route(_state("none")) == "booking_summary"


def test_notify_owner_leaves_decision_with_owner():
    out = notify_owner(_state("emergency", location_hint="kitchen"))
    assert out["route"] == "notify_owner"
    assert "You decide the level" in out["action"]["text"]
    assert "kitchen" in out["action"]["text"]


def test_booking_summary_flags_missing_callback_number():
    out = booking_summary(_state("none"))
    assert out["action"]["needs_callback_number"] is True
    out2 = booking_summary(_state("none", callback_number_given=True))
    assert out2["action"]["needs_callback_number"] is False


def test_elevated_becomes_priority_not_emergency():
    assert booking_summary(_state("elevated"))["action"]["priority"] == "elevated"
