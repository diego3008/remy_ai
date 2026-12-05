from langgraph.graph import END, START, StateGraph

from src.graphs.business_inquiry_graph import business_inquiry_graph
from src.graphs.customer_graph import customer_graph
from src.graphs.menu_graph import menu_graph
from src.nodes import NODES
from src.settings import load_settings
from src.state import MainState

# Declared categories that act on an order or ask about one. There is no order flow yet, so they get a
# fixed reply: models here claimed that orders were changed, or sent customers to an app to track them.
FIXED_ORDER_CATEGORIES = {"order_change", "confirmation", "order_inquiry"}

# Declared categories that get a generic LLM reply. Everything outside the declared set goes to fallback.
RESPOND_CATEGORIES = {
    "decline",
    "greeting",
    "customer_complaint",
    "customer_feedback",
}


# While the agent waits for an answer, these categories are a real question of their own: they go to
# their usual route and the pending question is asked again afterwards. Everything else is read first
# as the answer. The list can grow later.
INTERRUPTING_CATEGORIES = {"menu_inquiry", "business_inquiry", "customer_complaint", "order_inquiry"}

# Branches a pending question may continue in (`next_flow` must be one of them).
FLOW_ROUTES = {"customer", "menu", "business_inquiry"}


def route_by_category(state: MainState) -> str:
    category = state.get("message_category")
    if state.get("pending_question") and category not in INTERRUPTING_CATEGORIES:
        next_flow = state.get("next_flow")
        return next_flow if next_flow in FLOW_ROUTES else "fallback"
    if category == "new_order" and not state.get("customer_id"):
        return "customer"  # first order of a customer the agent does not know
    if category == "business_inquiry":
        return "business_inquiry"
    if category in ("menu_inquiry", "new_order"):
        return "menu"
    if category in FIXED_ORDER_CATEGORIES:
        return "order_unavailable"
    if category in RESPOND_CATEGORIES:
        return "respond"
    return "fallback"  # unrelated, an unknown value, "", None, or no category


class MainGraph:

    def __init__(self, checkpointer=None):
        """`checkpointer` is for tests that run several turns on one thread. The LangGraph server
        supplies its own, so the module-level `main_graph` is built without one."""

        workflow = StateGraph(MainState)

        workflow.add_node("add_message", NODES["add_message"])
        workflow.add_node("categorize", NODES["categorize"])
        workflow.add_node("respond", NODES["respond"])
        workflow.add_node("fallback", NODES["fallback"])
        workflow.add_node("order_unavailable", NODES["order_unavailable"])
        workflow.add_node("business_inquiry", business_inquiry_graph)
        workflow.add_node("menu", menu_graph)
        workflow.add_node("customer", customer_graph)
        workflow.add_node("should_compact", NODES["should_compact"])
        workflow.add_node("soft_reset", NODES["soft_reset"])
        workflow.add_node("repeat_pending", NODES["repeat_pending"])

        workflow.add_edge(START, "add_message")
        workflow.add_edge("add_message", "soft_reset")
        workflow.add_edge("soft_reset", "should_compact")
        workflow.add_edge("should_compact", "categorize")
        workflow.add_conditional_edges(
            "categorize",
            route_by_category,
            {
                "business_inquiry": "business_inquiry",
                "menu": "menu",
                "customer": "customer",
                "respond": "respond",
                "fallback": "fallback",
                "order_unavailable": "order_unavailable",
            },
        )
        # The flows that answer a question of their own go through repeat_pending, which adds the
        # question the agent is still waiting on. The customer flow asks its own questions.
        workflow.add_edge("business_inquiry", "repeat_pending")
        workflow.add_edge("menu", "repeat_pending")
        workflow.add_edge("respond", "repeat_pending")
        workflow.add_edge("fallback", "repeat_pending")
        workflow.add_edge("order_unavailable", "repeat_pending")
        workflow.add_edge("repeat_pending", END)
        workflow.add_edge("customer", END)

        self.graph = workflow.compile(checkpointer=checkpointer)


load_settings()  # fail at startup if REMY_API_URL or BUSINESS_ID is missing or invalid

main_graph = MainGraph().graph
