"""Structured outputs. The model fills these; everything downstream is typed."""
from typing import Literal, Optional
from pydantic import BaseModel, Field

Intent = Literal["new_job", "existing_job", "estimate_request", "billing", "other"]
EmergencyLevel = Literal["none", "elevated", "emergency"]
Trade = Literal["plumbing", "electrical", "hvac"]


class JobDetails(BaseModel):
    problem: str = Field(description="One sentence: what the caller needs fixed or quoted.")
    location_hint: Optional[str] = Field(default=None, description="Where in the property, if said.")
    preferred_time: Optional[str] = Field(default=None, description="When the caller wants someone, if said.")
    callback_number_given: bool = Field(default=False, description="True only if the caller stated a phone number.")


class CallClassification(BaseModel):
    """What the agent concludes about one call. The owner, not the agent, decides what counts as an emergency;
    the agent only flags. 'emergency' is reserved for active hazard to people or property right now."""
    intent: Intent
    emergency_level: EmergencyLevel
    trade: Trade
    details: JobDetails
    confidence: float = Field(ge=0.0, le=1.0, description="Agent's confidence in intent and emergency_level together.")
