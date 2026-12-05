from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from src.prompts import RESPOND_AFTER_ORDER_PROMPT, RESPOND_PROMPT
from src.state import MainState


def respond_node(state: MainState) -> dict:

    last_order = state.get("last_order")
    prompt = RESPOND_AFTER_ORDER_PROMPT.format(last_order=last_order) if last_order else RESPOND_PROMPT
    instructions = [SystemMessage(content=prompt)]
    summary = state.get("conversation_summary")
    if summary:
        # compact_context removed the older messages and kept their summary here.
        instructions.append(
            SystemMessage(content=f"Summary of the earlier conversation:\n{summary}")
        )
    messages = instructions + list(state["messages"])

    model = ChatOpenAI(model="gpt-6-luna")
    response = model.invoke(messages)

    return {"messages": [response]}
