

from src.state import MainState


def add_message_node(state: MainState) -> dict:

    last_message = state["messages"][-1]
    body = last_message.content if hasattr(last_message, "content") else str(last_message)
    
    if not str(body).strip():
        return {}

    return {
        "current_message": last_message
    }