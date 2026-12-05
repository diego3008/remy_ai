import asyncio
import importlib

import pytest
from langchain_core.messages import AIMessage

from src.graphs.main_graph import MainGraph
from src.nodes import NODES
from src.nodes import rag_answer_node as rag_module
from src.prompts import MESSAGE_CATEGORIZER_PROMPT, ORDER_UNAVAILABLE_MESSAGE
from src.structured_outputs import MessageCategory
from tests.fakes import dish, make_recording_llm, menu


answer_module = importlib.import_module("src.nodes.answer_menu_node")


def build_graph(monkeypatch, category):
    def fake_categorize(state):
        return {"message_category": category}

    def fake_respond(state):
        return {"messages": [AIMessage(content="generic response")]}

    monkeypatch.setitem(NODES, "categorize", fake_categorize)
    monkeypatch.setitem(NODES, "respond", fake_respond)
    return MainGraph().graph


def ask(graph, text, **extra):
    return asyncio.run(graph.ainvoke({"messages": [("user", text)], **extra}))


def seed(fake):
    fake.menus = [menu(1, "Brunch")]
    fake.dishes = [dish(1, 1, "Hot cakes", price="55.50"), dish(2, 1, "Huevos", price="70.00")]


@pytest.mark.parametrize("category", ["menu_inquiry", "new_order"])
def test_menu_message_runs_through_menu_subgraph(monkeypatch, fake_remy_api, category):
    seed(fake_remy_api)
    llm = make_recording_llm("Hay hot cakes y huevos.")
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    graph = build_graph(monkeypatch, category)

    # a known customer: a first order from an unknown customer starts the customer flow instead
    result = ask(graph, "¿Qué tienen?", customer_id=5)

    assert not result.get("current_flow")
    assert result["messages"][-1].content == "Hay hot cakes y huevos."
    assert "Hot cakes" in llm.prompts[0] and "55.50" in llm.prompts[0]
    assert len(fake_remy_api.requests) == 2  # menus, dishes
    assert all(m.content != "generic response" for m in result["messages"])


def test_menu_is_fetched_fresh_every_turn(monkeypatch, fake_remy_api):
    seed(fake_remy_api)
    llm = make_recording_llm()
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    graph = build_graph(monkeypatch, "menu_inquiry")

    ask(graph, "¿Qué tienen?")
    fake_remy_api.dishes = [dish(2, 1, "Huevos", price="70.00")]  # Hot cakes sold out
    ask(graph, "¿Y ahora?")

    assert "Hot cakes" in llm.prompts[0]
    assert "Hot cakes" not in llm.prompts[1]


def test_menu_error_is_reset_after_a_good_turn(monkeypatch, fake_remy_api):
    seed(fake_remy_api)
    llm = make_recording_llm()
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    graph = build_graph(monkeypatch, "menu_inquiry")

    fake_remy_api.status = 500
    first = ask(graph, "¿Qué tienen?")
    fake_remy_api.status = 200
    second = ask(graph, "¿Qué tienen?")

    assert first["menu_error"] and first["menu"] == []
    assert second["menu_error"] == "" and second["menu"]


@pytest.mark.parametrize(
    "category", ["order_change", "confirmation", "decline", "greeting", "customer_complaint"]
)
def test_other_declared_categories_make_no_remy_api_call(monkeypatch, fake_remy_api, category):
    graph = build_graph(monkeypatch, category)
    result = ask(graph, "ok")

    order_action = category in ("order_change", "confirmation")
    expected = ORDER_UNAVAILABLE_MESSAGE if order_action else "generic response"
    assert result["messages"][-1].content == expected
    assert fake_remy_api.requests == []


def test_menu_inquiry_is_a_declared_category_and_in_the_prompt():
    assert MessageCategory.menu_inquiry.value == "menu_inquiry"
    assert "menu_inquiry" in MESSAGE_CATEGORIZER_PROMPT
    assert "availab" in MESSAGE_CATEGORIZER_PROMPT.lower()


def test_unrelated_is_a_declared_category_and_in_the_prompt():
    assert MessageCategory.unrelated.value == "unrelated"
    assert "**unrelated**" in MESSAGE_CATEGORIZER_PROMPT


def test_existing_nodes_are_still_registered():
    assert {"add_message", "respond", "categorize", "fetch_menu", "answer_menu", "fallback"} <= set(NODES)
