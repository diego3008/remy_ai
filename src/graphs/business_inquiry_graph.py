

from langgraph.graph import StateGraph

from state import BusinessInquiryState


class BusinessInquiryGraph:

    def __init__(self):
        workflow = StateGraph(BusinessInquiryState)

        workflow.add_node()