from langchain_core.messages import AIMessage

from src.prompts import ORDER_REGISTERED_MESSAGE, ORDER_UNAVAILABLE_MESSAGE
from src.state import MainState


def order_unavailable_node(state: MainState) -> dict:
    """Fixed reply to a confirmation, order change or status question, which the agent cannot
    handle yet. No LLM call."""
    text = ORDER_REGISTERED_MESSAGE if state.get("last_order") else ORDER_UNAVAILABLE_MESSAGE
    return {"messages": [AIMessage(content=text)]}
