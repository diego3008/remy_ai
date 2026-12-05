

from src.nodes.add_message_node import add_message_node
from src.nodes.answer_menu_node import answer_menu_node
from src.nodes.fallback_node import fallback_node
from src.nodes.fetch_menu_node import fetch_menu_node
from src.nodes.respond_node import respond_node
from src.nodes.order_unavailable_node import order_unavailable_node
from src.nodes.soft_reset_node import soft_reset_node
from src.nodes.message_categorizer import message_categorizer_node
from src.nodes.compact_context import compact_context_node
from src.nodes.repeat_pending_node import repeat_pending_node
from src.nodes.customer_nodes import (
    ask_next_question_node,
    find_or_create_customer_node,
    read_answer_node,
    repeat_question_node,
)

NODES = {
    "add_message": add_message_node,
    "respond": respond_node,
    "categorize": message_categorizer_node,
    "fetch_menu": fetch_menu_node,
    "answer_menu": answer_menu_node,
    "should_compact": compact_context_node,
    "soft_reset": soft_reset_node,
    "fallback": fallback_node,
    "order_unavailable": order_unavailable_node,
    "repeat_pending": repeat_pending_node,
    "customer_read_answer": read_answer_node,
    "customer_ask_next_question": ask_next_question_node,
    "customer_repeat_question": repeat_question_node,
    "customer_find_or_create": find_or_create_customer_node,
}
