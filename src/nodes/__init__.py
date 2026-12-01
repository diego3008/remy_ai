

from src.nodes.add_message_node import add_message_node
from src.nodes.answer_menu_node import answer_menu_node
from src.nodes.fallback_node import fallback_node
from src.nodes.fetch_menu_node import fetch_menu_node
from src.nodes.respond_node import respond_node
from src.nodes.message_categorizer import message_categorizer_node
from src.nodes.compact_context import compact_context_node

NODES = {
    "add_message": add_message_node,
    "respond": respond_node,
    "categorize": message_categorizer_node,
    "fetch_menu": fetch_menu_node,
    "answer_menu": answer_menu_node,
    "should_compact": compact_context_node,
    "fallback": fallback_node,
}
