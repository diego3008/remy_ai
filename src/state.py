
from typing import Annotated, TypedDict

from langgraph.graph import add_messages


class MainState(TypedDict):
    messages: Annotated[list, add_messages]
    current_message: str
    response: str
    message_category: str
    current_flow: str
    retrieved_context: str
    menu: list
    menu_error: str
    conversation_summary: str
    pending_question: dict | None
    next_flow: str
    customer_draft: dict
    customer_id: int | None
    order_completed: bool  # set by the order flow; soft_reset acts on the next message
    last_order: str  # what was ordered and when; survives the reset


class BusinessInquiryState(TypedDict):
    messages: Annotated[list, add_messages]
    current_message: str
    current_flow: str
    retrieved_context: str


class MenuState(TypedDict):
    messages: Annotated[list, add_messages]
    current_message: str
    current_flow: str
    menu: list
    menu_error: str


class CustomerState(TypedDict):
    messages: Annotated[list, add_messages]
    current_flow: str
    pending_question: dict | None
    next_flow: str
    customer_draft: dict
    customer_id: int | None
    answer_ok: bool | None  # internal: did the last reply answer the pending question?
