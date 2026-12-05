import logging

from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from src import prompts
from src.helpers import helpers
from src.helpers.phone import normalize_phone
from src.helpers.remy_api_client import RemyApiConflict, RemyApiError
from src.models.customer import CustomerCreate, CustomerFilters, CustomerRead
from src.settings import load_settings
from src.state import CustomerState
from src.structured_outputs import ExtractedName

logger = logging.getLogger(__name__)

MAX_RETRIES = 3  # a question is repeated at most this many times; the next failure gives up
CUSTOMERS_PATH = "/api/v1/customers"
MAX_NAME_LENGTH = 120  # remy_api's limit


def name_extractor():
    prompt = PromptTemplate(template=prompts.EXTRACT_NAME_PROMPT, input_variables=["message"])
    llm = ChatOpenAI(model="gpt-6-luna")
    return prompt | llm.with_structured_output(ExtractedName)


def _latest_text(state: CustomerState) -> str:
    content = state["messages"][-1].content
    return content if isinstance(content, str) else str(content)


def _ask(key: str, text: str) -> dict:
    return {
        "messages": [AIMessage(content=text)],
        "pending_question": {"key": key, "text": text, "attempts": 0},
        "next_flow": "customer",
        "current_flow": "customer",
    }


def _give_up() -> dict:
    """Stop asking. The draft is kept, so a later order only asks for what is still missing."""
    return {
        "messages": [AIMessage(content=prompts.GIVE_UP_MESSAGE)],
        "pending_question": None,
        "next_flow": "",
        "current_flow": "",
    }


def _done(customer_id: int, text: str) -> dict:
    return {
        "messages": [AIMessage(content=text)],
        "customer_id": customer_id,
        "customer_draft": {},
        "pending_question": None,
        "next_flow": "",
        "current_flow": "",
    }


def _failures_so_far(state: CustomerState, key: str) -> int:
    pending = state.get("pending_question") or {}
    return pending.get("attempts", 0) if pending.get("key") == key else 0


async def read_answer_node(state: CustomerState) -> dict:
    """Read the customer's reply as the answer to the pending question, and say whether it fit."""
    pending = state.get("pending_question")
    if not pending:
        return {"answer_ok": None}

    draft = dict(state.get("customer_draft") or {})
    key = pending["key"]
    text = _latest_text(state)

    if key == "customer_name":
        try:
            extracted = await name_extractor().ainvoke({"message": text})
            name = (extracted.name or "").strip()
        except Exception:
            logger.exception("Could not read a name from the message")
            name = ""
        if name and len(name) <= MAX_NAME_LENGTH:
            draft["name"] = name
            return {"customer_draft": draft, "answer_ok": True}
        return {"answer_ok": False}

    if key == "customer_phone":
        phone = normalize_phone(text, load_settings().default_country_code)
        if phone:
            draft["phone"] = phone
            return {"customer_draft": draft, "answer_ok": True}
        return {"answer_ok": False}

    if key == "customer_save":
        return {"answer_ok": True}  # any reply means "yes, try again"; the data is already in the draft

    return {"answer_ok": False}


def ask_next_question_node(state: CustomerState) -> dict:
    """Ask for the first thing the draft is missing: the name, then the phone."""
    draft = dict(state.get("customer_draft") or {})
    if not draft.get("name"):
        question = _ask("customer_name", prompts.ASK_NAME_MESSAGE)
    else:
        question = _ask("customer_phone", prompts.ASK_PHONE_MESSAGE)
    return {**question, "customer_draft": draft}  # always written, so the key exists from the first turn


def repeat_question_node(state: CustomerState) -> dict:
    """The reply did not fit: ask again, or give up after MAX_RETRIES repeats."""
    pending = state["pending_question"]
    attempts = pending.get("attempts", 0) + 1
    if attempts > MAX_RETRIES:
        return _give_up()

    text = {
        "customer_name": prompts.NAME_NOT_UNDERSTOOD_MESSAGE,
        "customer_phone": prompts.INVALID_PHONE_MESSAGE,
    }.get(pending["key"], pending["text"])
    return {
        "messages": [AIMessage(content=text)],
        "pending_question": {**pending, "attempts": attempts},
    }


def _save_failed(state: CustomerState) -> dict:
    attempts = _failures_so_far(state, "customer_save") + 1
    if attempts > MAX_RETRIES:
        return _give_up()
    return {
        "messages": [AIMessage(content=prompts.SAVE_FAILED_MESSAGE)],
        "pending_question": {
            "key": "customer_save",
            "text": prompts.RETRY_SAVE_QUESTION,
            "attempts": attempts,
        },
        "next_flow": "customer",
        "current_flow": "customer",
    }


async def find_or_create_customer_node(state: CustomerState) -> dict:
    """Find the customer by phone, or create it. An existing customer keeps its stored name."""
    business_id = load_settings().business_id
    draft = state["customer_draft"]
    get_all = helpers["remy_api_get_all"]
    filters = CustomerFilters(business_id=business_id, phone=draft["phone"])

    try:
        existing = await get_all(CUSTOMERS_PATH, filters, CustomerRead)
        if existing:
            return _done(existing[0].id, prompts.PHONE_ALREADY_REGISTERED_MESSAGE)

        body = CustomerCreate(business_id=business_id, phone=draft["phone"], name=draft.get("name"))
        try:
            created = await helpers["remy_api_post"](CUSTOMERS_PATH, body, CustomerRead)
        except RemyApiConflict:
            # Someone registered this phone between our lookup and our POST: read it again.
            existing = await get_all(CUSTOMERS_PATH, filters, CustomerRead)
            if not existing:
                raise
            return _done(existing[0].id, prompts.PHONE_ALREADY_REGISTERED_MESSAGE)
    except RemyApiError as exc:
        logger.error("Could not save the customer: %s (status %s)", exc, exc.status)
        return _save_failed(state)

    return _done(created.id, prompts.CUSTOMER_CREATED_MESSAGE.format(name=draft.get("name") or ""))
