from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from src.prompts import BUSINESS_INQUIRY_PROMPT
from src.state import BusinessInquiryState
from src.utils.rag_utils import retrieve_context


@tool
def search_restaurant_info(query: str) -> str:
    """Search the restaurant knowledge base (menu, prices, ingredients, location, service)."""
    return retrieve_context(query)


def rag_answer_node(state: BusinessInquiryState) -> dict:
    """Retrieve context for the customer's question via the RAG tool and answer it."""
    current = state.get("current_message")
    question = getattr(current, "content", current) or ""
    if not str(question).strip():
        question = state["messages"][-1].content

    context = search_restaurant_info.invoke({"query": str(question)})

    prompt = PromptTemplate(
        template=BUSINESS_INQUIRY_PROMPT,
        input_variables=["context", "question"],
    )
    llm = ChatOpenAI(model="gpt-6-luna")
    answer = (prompt | llm).invoke({"context": context, "question": str(question)})

    return {
        "messages": [answer],
        "retrieved_context": context,
        "current_flow": "business_inquiry",
    }
