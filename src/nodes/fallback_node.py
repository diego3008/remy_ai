from langchain_core.messages import AIMessage

from src.prompts import FALLBACK_MESSAGE
from src.state import MainState


def fallback_node(state: MainState) -> dict:
    """Fixed reply for a message that matched no declared category. No LLM and no remy_api call."""
    return {"messages": [AIMessage(content=FALLBACK_MESSAGE)], "current_flow": "fallback"}
