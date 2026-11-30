import asyncio
import importlib
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.graphs.main_graph import MainGraph
from src.nodes import NODES
from src.nodes import message_categorizer as categorizer_module
from src.nodes import rag_answer_node as rag_module
from src.nodes.fallback_node import fallback_node
from src.prompts import FALLBACK_MESSAGE

answer_module = importlib.import_module("src.nodes.answer_menu_node")
respond_module = importlib.import_module("src.nodes.respond_node")


EXPECTED = "Lo siento, con eso no puedo ayudarte. Pero sí puedo ayudarte con tu pedido de comida."


class ExplodingLLM:
    def __init__(self, *args, **kwargs):
        raise AssertionError("the fallback must not call an LLM")


def test_fallback_message_wording():
    # Proposed wording, pending Diego's approval (Q-AI-6).
    assert FALLBACK_MESSAGE == EXPECTED


def test_fallback_node_returns_the_fixed_text():
    result = fallback_node({"messages": [HumanMessage(content="¿quién ganó el partido?")]})
    assert isinstance(result["messages"][0], AIMessage)
    assert result["messages"][0].content == FALLBACK_MESSAGE
    assert result["current_flow"] == "fallback"


@pytest.mark.parametrize("category", ["unrelated", "banana", "", None])
def test_unmatched_message_gets_the_fixed_reply_and_touches_nothing(
    monkeypatch, fake_remy_api, category
):
    for module in (answer_module, rag_module, respond_module):
        monkeypatch.setattr(module, "ChatOpenAI", ExplodingLLM)
    monkeypatch.setitem(NODES, "categorize", lambda state: {"message_category": category})
    graph = MainGraph().graph

    result = asyncio.run(graph.ainvoke({"messages": [("user", "¿quién ganó el partido?")]}))

    assert result["messages"][-1].content == EXPECTED
    assert result["current_flow"] == "fallback"
    assert fake_remy_api.requests == []


def _categorizer_state():
    msg = HumanMessage(content="hola")
    return {"messages": [msg], "current_message": msg, "message_category": "greeting"}


def test_categorizer_exception_leaves_no_category(monkeypatch):
    class Boom:
        def invoke(self, _):
            raise RuntimeError("model down")

    monkeypatch.setattr(categorizer_module, "message_categorizer", lambda: Boom())
    result = categorizer_module.message_categorizer_node(_categorizer_state())
    assert result["message_category"] is None  # also overwrites the stale "greeting"


def test_categorizer_invalid_structured_output_leaves_no_category(monkeypatch):
    class Odd:
        def invoke(self, _):
            return SimpleNamespace(category="banana")  # a str has no .value

    monkeypatch.setattr(categorizer_module, "message_categorizer", lambda: Odd())
    result = categorizer_module.message_categorizer_node(_categorizer_state())
    assert result["message_category"] is None


def test_categorizer_valid_output_is_unchanged(monkeypatch):
    class Good:
        def invoke(self, _):
            return SimpleNamespace(category=SimpleNamespace(value="menu_inquiry"))

    monkeypatch.setattr(categorizer_module, "message_categorizer", lambda: Good())
    result = categorizer_module.message_categorizer_node(_categorizer_state())
    assert result["message_category"] == "menu_inquiry"


def test_categorizer_failure_end_to_end_reaches_fallback(monkeypatch, fake_remy_api):
    class Boom:
        def invoke(self, _):
            raise RuntimeError("model down")

    monkeypatch.setattr(categorizer_module, "message_categorizer", lambda: Boom())
    for module in (answer_module, rag_module, respond_module):
        monkeypatch.setattr(module, "ChatOpenAI", ExplodingLLM)
    graph = MainGraph().graph

    result = asyncio.run(graph.ainvoke({"messages": [("user", "hola")]}))

    assert result["messages"][-1].content == EXPECTED
    assert fake_remy_api.requests == []
