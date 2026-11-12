
from typing import Annotated, TypedDict

from langgraph.graph import add_messages


class MainState(TypedDict):
    messages: Annotated[list, add_messages]
    current_message: str
    response: str
    message_category: str
    current_flow: str
    retrieved_context: str


class BusinessInquiryState(TypedDict):
    messages: Annotated[list, add_messages]
    current_message: str
    current_flow: str
    retrieved_context: str
