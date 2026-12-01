from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from src.state import MainState


def respond_node(state: MainState) -> dict:

    messages = list(state["messages"])
    summary = state.get("conversation_summary")
    if summary:
        # compact_context removed the older messages and kept their summary here.
        messages = [
            SystemMessage(content=f"Summary of the earlier conversation:\n{summary}")
        ] + messages

    model = ChatOpenAI(model="gpt-6-luna")
    response = model.invoke(messages)

    return {"messages": [response]}
