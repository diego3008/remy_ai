from langchain_core.messages import AIMessage

from src.state import MainState


def repeat_pending_node(state: MainState) -> dict:
    """After a flow answered an interruption, add the question the agent is still waiting on.

    remy_api sends Telegram only the last AI message, so the question is added to that message,
    not sent as a second one: the new message has the same id, which makes `add_messages` replace it.
    The customer flow asks its own questions and does not go through this node.
    """
    question = state.get("pending_question") or {}
    text = question.get("text")
    messages = state.get("messages") or []
    last = messages[-1] if messages else None

    if not text or not isinstance(last, AIMessage) or not last.id:
        return {}

    content = last.content if isinstance(last.content, str) else str(last.content)
    return {"messages": [AIMessage(content=f"{content}\n\n{text}", id=last.id)]}
