

from src.nodes.add_message_node import add_message_node
from src.nodes.respond_node import respond_node
from src.nodes.message_categorizer import message_categorizer_node
from src.nodes.compact_context import compact_context_node

NODES = {
    "add_message": add_message_node,
    "respond": respond_node,
    "categorize": message_categorizer_node,
    "should_compact": compact_context_node
}