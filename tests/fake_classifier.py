"""A keyword classifier standing in for the model so the graph, router and evaluator are tested without network."""
from call_router.schemas import CallClassification, JobDetails

EMERGENCY_WORDS = ("smell gas", "spark", "burning", "coming through the ceiling", "no heat")
ELEVATED_WORDS = ("warm air",)


def fake_classify(transcript: str) -> CallClassification:
    t = transcript.lower()
    if any(w in t for w in EMERGENCY_WORDS):
        level = "emergency"
    elif any(w in t for w in ELEVATED_WORDS):
        level = "elevated"
    else:
        level = "none"
    if "quote" in t or "price" in t:
        intent = "estimate_request"
    elif "charged" in t or "invoice" in t:
        intent = "billing"
    elif "yesterday" in t or "installed" in t and "charged" not in t:
        intent = "existing_job"
    else:
        intent = "new_job"
    if any(w in t for w in ("breaker", "outlet", "spark", "ceiling fan")):
        trade = "electrical"
    elif any(w in t for w in ("ac ", "furnace", "heat", "thermostat")):
        trade = "hvac"
    else:
        trade = "plumbing"
    return CallClassification(
        intent=intent, emergency_level=level, trade=trade,
        details=JobDetails(problem=transcript[:60], callback_number_given="330 555" in transcript),
        confidence=0.9,
    )
