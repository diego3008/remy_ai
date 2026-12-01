from langgraph.graph import END, START, StateGraph

from src.nodes import NODES
from src.state import CustomerState


def route_after_read(state: CustomerState) -> str:
    if state.get("answer_ok") is False:
        return "repeat"
    draft = state.get("customer_draft") or {}
    if draft.get("name") and draft.get("phone"):
        return "save"
    return "ask"


class CustomerGraph:
    """Asks for the name and the phone, then finds or creates the customer in remy_api."""

    def __init__(self, checkpointer=None):
        workflow = StateGraph(CustomerState)

        workflow.add_node("read_answer", NODES["customer_read_answer"])
        workflow.add_node("ask_next_question", NODES["customer_ask_next_question"])
        workflow.add_node("repeat_question", NODES["customer_repeat_question"])
        workflow.add_node("find_or_create_customer", NODES["customer_find_or_create"])

        workflow.add_edge(START, "read_answer")
        workflow.add_conditional_edges(
            "read_answer",
            route_after_read,
            {"ask": "ask_next_question", "repeat": "repeat_question", "save": "find_or_create_customer"},
        )
        workflow.add_edge("ask_next_question", END)
        workflow.add_edge("repeat_question", END)
        workflow.add_edge("find_or_create_customer", END)

        self.graph = workflow.compile(checkpointer=checkpointer)


customer_graph = CustomerGraph().graph
