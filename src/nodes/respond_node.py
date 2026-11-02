from langchain_openai import ChatOpenAI

from src.state import MainState


def respond_node(state: MainState) -> dict:

    model = ChatOpenAI(model="gpt-6-luna")
    response = model.invoke(state["messages"])

    return {"messages": [response]}
