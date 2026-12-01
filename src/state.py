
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
