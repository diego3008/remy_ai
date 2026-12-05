from langchain_core.messages import RemoveMessage

from src.state import MainState


def soft_reset_node(state: MainState) -> dict:
    """Start a clean conversation on the first message after a completed order.

    The order flow (not built yet) sets `order_completed` and `last_order` when it completes an
    order. The reset waits for the next message so that the order's confirmation is still the
    reply remy_api sends. `customer_id` and `last_order` are kept.
    """
    if not state.get("order_completed"):
        return {}

    return {
        "messages": [RemoveMessage(id=message.id) for message in state["messages"][:-1]],
        "conversation_summary": "",
        "retrieved_context": "",
        "menu": [],
        "menu_error": "",
        "current_flow": "",
        "next_flow": "",
        "pending_question": None,
        "customer_draft": {},
        "order_completed": False,
    }
