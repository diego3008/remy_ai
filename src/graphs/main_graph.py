from langgraph.graph import END, START, StateGraph

from src.graphs.business_inquiry_graph import business_inquiry_graph
from src.graphs.menu_graph import menu_graph
from src.nodes import NODES
from src.settings import load_settings
from src.state import MainState

# Declared categories that get a generic LLM reply. Everything outside the declared set goes to fallback.
RESPOND_CATEGORIES = {
    "order_change",
    "confirmation",
    "decline",
    "greeting",
    "customer_complaint",
    "customer_feedback",
}


def route_by_category(state: MainState) -> str:
    category = state.get("message_category")
    if category == "business_inquiry":
        return "business_inquiry"
    if category in ("menu_inquiry", "new_order"):
        return "menu"
    if category in RESPOND_CATEGORIES:
        return "respond"
    return "fallback"  # unrelated, an unknown value, "", None, or no category


class MainGraph:

    def __init__(self):

        workflow = StateGraph(MainState)

        workflow.add_node("add_message", NODES["add_message"])
        workflow.add_node("categorize", NODES["categorize"])
        workflow.add_node("respond", NODES["respond"])
        workflow.add_node("fallback", NODES["fallback"])
        workflow.add_node("business_inquiry", business_inquiry_graph)
        workflow.add_node("menu", menu_graph)
        workflow.add_node("should_compact", NODES["should_compact"])

        workflow.add_edge(START, "add_message")
        workflow.add_edge("add_message", "should_compact")
        workflow.add_edge("should_compact", "categorize")
        workflow.add_conditional_edges(
            "categorize",
            route_by_category,
            {
                "business_inquiry": "business_inquiry",
                "menu": "menu",
                "respond": "respond",
                "fallback": "fallback",
            },
        )
        workflow.add_edge("business_inquiry", END)
        workflow.add_edge("menu", END)
        workflow.add_edge("respond", END)
        workflow.add_edge("fallback", END)

        self.graph = workflow.compile()


load_settings()  # fail at startup if REMY_API_URL or BUSINESS_ID is missing or invalid

main_graph = MainGraph().graph
