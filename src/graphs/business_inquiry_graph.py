from langgraph.graph import END, START, StateGraph

from src.state import BusinessInquiryState


def business_inquiry_node(state: BusinessInquiryState) -> dict:
    # Placeholder: real inquiry handling (menu lookup / RAG) goes here.
    return {"current_flow": "business_inquiry"}


class BusinessInquiryGraph:

    def __init__(self):
        workflow = StateGraph(BusinessInquiryState)

        workflow.add_node("business_inquiry", business_inquiry_node)

        workflow.add_edge(START, "business_inquiry")
        workflow.add_edge("business_inquiry", END)

        self.graph = workflow.compile()


business_inquiry_graph = BusinessInquiryGraph().graph
