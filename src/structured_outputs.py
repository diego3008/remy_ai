from enum import Enum

from pydantic import BaseModel, Field


class MessageCategory(str, Enum):
    new_order = "new_order"
    order_change = "order_change"
    confirmation = "confirmation"
    customer_complaint = "customer_complaint"
    greeting = "greeting"
    customer_feedback = "customer_feedback"
    decline = "decline"
    business_inquiry = "business_inquiry"
    menu_inquiry = "menu_inquiry"
    unrelated = "unrelated"


class CategorizerMessageOutput(BaseModel):
    category: MessageCategory = Field(..., description="The category assigned to the message, indicating its type based on predefined rules.")
