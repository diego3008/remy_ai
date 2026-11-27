from langgraph.graph import END, START, StateGraph

from src.graphs.business_inquiry_graph import business_inquiry_graph
from src.nodes import NODES
from src.state import MainState


def route_by_category(state: MainState) -> str:
    if state.get("message_category") == "business_inquiry":
        return "business_inquiry"
    return "respond"


class MainGraph:

    def __init__(self):

        workflow = StateGraph(MainState)

        workflow.add_node("add_message", NODES["add_message"])
        workflow.add_node("should_compact", NODES["should_compact"])
        workflow.add_node("categorize", NODES["categorize"])
        workflow.add_node("respond", NODES["respond"])
        workflow.add_node("business_inquiry", business_inquiry_graph)

        workflow.add_edge(START, "add_message")
        workflow.add_edge("add_message", "should_compact")
        workflow.add_edge("should_compact", "categorize")
        workflow.add_conditional_edges(
            "categorize",
            route_by_category,
            {"business_inquiry": "business_inquiry", "respond": "respond"},
        )
        workflow.add_edge("business_inquiry", END)
        workflow.add_edge("respond", END)

        self.graph = workflow.compile()



main_graph = MainGraph().graph
