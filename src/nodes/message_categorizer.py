import logging

from langchain_openai import ChatOpenAI

from src.helpers import helpers
from src.prompts import MESSAGE_CATEGORIZER_PROMPT
from src.state import MainState
from langchain_core.prompts import PromptTemplate

from src.structured_outputs import CategorizerMessageOutput

logger = logging.getLogger(__name__)


def message_categorizer_node(state: MainState):

    body = state.get("current_message", "")
    if not body:
        
        state["current_message"] = "No message"
        return state

    body = state["current_message"]

    if not body:
        state["message_category"] = "no message"
        return state

    history = helpers["build_recent_history"](
        state["messages"], state.get("conversation_summary")
    )

    try:
        pending = (state.get("pending_question") or {}).get("text") or "None"
        result = message_categorizer().invoke(
            {"message": body, "history": history, "pending": pending}
        )
        category = result.category.value
    except Exception:
        # No category lets the router send the message to the fallback instead of crashing the run.
        logger.exception("Could not classify the message")
        category = None
    state["message_category"] = category

    return state



def message_categorizer():
    message_categorizer_prompt = PromptTemplate(
            template=MESSAGE_CATEGORIZER_PROMPT,
            input_variables=["message", "history", "pending"]

    )
    llm = ChatOpenAI(model="gpt-6-luna")
    
    return message_categorizer_prompt | llm.with_structured_output(CategorizerMessageOutput)

