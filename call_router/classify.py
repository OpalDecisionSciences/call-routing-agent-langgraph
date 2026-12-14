"""The classify node. The model is injected so tests run without network and the graph is the same either way."""
from typing import Callable
from .schemas import CallClassification

ClassifyFn = Callable[[str], CallClassification]

SYSTEM = (
    "You read a transcript of a phone call to a plumbing, electrical or HVAC business and fill the schema. "
    "Be conservative with emergency_level: 'emergency' only for an active hazard to people or property right now "
    "(gas smell, active flooding, sparking or burning, no heat with vulnerable people in freezing weather); "
    "'elevated' when it is urgent but contained; otherwise 'none'. The business owner decides what to do with the flag."
)


def make_anthropic_classifier(model: str = "claude-sonnet-5-5", temperature: float = 0.0) -> ClassifyFn:
    """Production classifier: Claude with structured output. Reads ANTHROPIC_API_KEY from the environment."""
    from langchain_anthropic import ChatAnthropic
    llm = ChatAnthropic(model=model, temperature=temperature).with_structured_output(CallClassification)

    def classify(transcript: str) -> CallClassification:
        return llm.invoke([("system", SYSTEM), ("human", transcript)])

    return classify


def make_classify_node(classify_fn: ClassifyFn):
    def classify_node(state: dict) -> dict:
        result = classify_fn(state["transcript"])
        return {"classification": result.model_dump()}
    return classify_node
