import pytest
from langchain_core.messages import AIMessage

from src.graphs.main_graph import MainGraph, route_by_category
from src.nodes import NODES
from src.nodes import rag_answer_node as rag_node_module


def test_router_sends_business_inquiry_to_subgraph():
    assert route_by_category({"message_category": "business_inquiry"}) == "business_inquiry"


@pytest.mark.parametrize("category", ["new_order", "greeting", "decline", "", None])
def test_router_sends_other_categories_to_respond(category):
    assert route_by_category({"message_category": category}) == "respond"


def test_subgraph_is_wired_into_main_graph():
    graph = MainGraph().graph.get_graph()
    assert "business_inquiry" in graph.nodes
    edges = {(e.source, e.target) for e in graph.edges}
    assert ("categorize", "business_inquiry") in edges
    assert ("categorize", "respond") in edges
    assert ("business_inquiry", "__end__") in edges


def _build_graph(monkeypatch, category):
    def fake_categorize(state):
        return {"message_category": category}

    def fake_respond(state):
        return {"messages": [AIMessage(content="generic response")]}

    monkeypatch.setitem(NODES, "categorize", fake_categorize)
    monkeypatch.setitem(NODES, "respond", fake_respond)
    return MainGraph().graph


class _FakeLLM:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, prompt_value, *args, **kwargs):
        return AIMessage(content="Abrimos a las 9am.")


def test_business_inquiry_message_runs_through_subgraph(monkeypatch):
    monkeypatch.setattr(rag_node_module, "retrieve_context", lambda q: "Horario: 9am-10pm")
    monkeypatch.setattr(rag_node_module, "ChatOpenAI", _FakeLLM)
    graph = _build_graph(monkeypatch, "business_inquiry")
    result = graph.invoke({"messages": [("user", "¿A qué hora abren?")]})

    assert result["current_flow"] == "business_inquiry"
    assert result["retrieved_context"] == "Horario: 9am-10pm"
    assert result["messages"][-1].content == "Abrimos a las 9am."
    assert all(m.content != "generic response" for m in result["messages"])


def test_other_message_skips_subgraph(monkeypatch):
    graph = _build_graph(monkeypatch, "new_order")
    result = graph.invoke({"messages": [("user", "Quiero una hamburguesa")]})

    assert result.get("current_flow") != "business_inquiry"
    assert result["messages"][-1].content == "generic response"
