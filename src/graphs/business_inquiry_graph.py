from langgraph.graph import END, START, StateGraph

from src.nodes.rag_answer_node import rag_answer_node
from src.state import BusinessInquiryState


class BusinessInquiryGraph:

    def __init__(self):
        workflow = StateGraph(BusinessInquiryState)

        workflow.add_node("business_inquiry", rag_answer_node)

        workflow.add_edge(START, "business_inquiry")
        workflow.add_edge("business_inquiry", END)

        self.graph = workflow.compile()


business_inquiry_graph = BusinessInquiryGraph().graph
