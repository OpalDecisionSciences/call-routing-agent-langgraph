"""Graph state. One TypedDict, every node reads and returns a slice of it."""
from typing import Optional, TypedDict


class CallState(TypedDict, total=False):
    call_id: str
    transcript: str
    classification: dict          # CallClassification.model_dump()
    route: str                    # "notify_owner" | "booking_summary"
    action: dict                  # what the acting node produced
    expected: dict                # label for evaluation (synthetic data only)
    evaluation: Optional[dict]    # per-call score
