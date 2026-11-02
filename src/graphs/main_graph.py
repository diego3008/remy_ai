from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from src.nodes import NODES
from src.state import MainState


class MainGraph:

    def __init__(self):

        workflow = StateGraph(MainState)

        workflow.add_node("add_message", NODES["add_message"])
        workflow.add_node("categorize", NODES["categorize"])
        workflow.add_node("respond", NODES["respond"])

        workflow.add_edge(START, "add_message")
        workflow.add_edge("add_message", "categorize")
        workflow.add_edge("categorize", "respond")
        workflow.add_edge("respond", END)

        self.graph = workflow.compile()



main_graph = MainGraph().graph
