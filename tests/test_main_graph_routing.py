import pytest
from langchain_core.messages import AIMessage

from src.graphs.main_graph import MainGraph, route_by_category
from src.nodes import NODES
from src.nodes import rag_answer_node as rag_node_module


def test_router_sends_business_inquiry_to_subgraph():
    assert route_by_category({"message_category": "business_inquiry"}) == "business_inquiry"


@pytest.mark.parametrize("category", ["menu_inquiry", "new_order"])
def test_router_sends_menu_categories_to_menu_subgraph(category):
    assert route_by_category({"message_category": category, "customer_id": 5}) == "menu"


@pytest.mark.parametrize(
    "category",
    [
        "decline",
        "greeting",
        "customer_complaint",
        "customer_feedback",
    ],
)
def test_router_keeps_declared_categories_on_respond(category):
    assert route_by_category({"message_category": category}) == "respond"


@pytest.mark.parametrize("category", ["order_change", "confirmation"])
def test_router_answers_order_actions_with_the_unavailable_node(category):
    # The order flow does not exist yet, so no model may answer these: it claimed orders were confirmed.
    assert route_by_category({"message_category": category}) == "order_unavailable"
    assert route_by_category({"message_category": category, "customer_id": 5}) == "order_unavailable"


@pytest.mark.parametrize("category", ["", None, "banana", "no message"])
def test_router_sends_unmatched_to_fallback(category):
    assert route_by_category({"message_category": category}) == "fallback"


def test_router_sends_unrelated_to_fallback():
    assert route_by_category({"message_category": "unrelated"}) == "fallback"


def test_router_sends_missing_category_to_fallback():
    assert route_by_category({}) == "fallback"


PENDING = {"key": "customer_name", "text": "¿A nombre de quién hago el pedido?", "attempts": 0}


@pytest.mark.parametrize(
    "category",
    ["greeting", "confirmation", "decline", "new_order", "customer_feedback", "unrelated", "order_change", "", None],
)
def test_a_pending_question_sends_non_interrupting_replies_to_next_flow(category):
    state = {"message_category": category, "pending_question": PENDING, "next_flow": "customer"}
    assert route_by_category(state) == "customer"


@pytest.mark.parametrize(
    ("category", "route"),
    [
        ("menu_inquiry", "menu"),
        ("business_inquiry", "business_inquiry"),
        ("customer_complaint", "respond"),
        ("order_inquiry", "order_unavailable"),
    ],
)
def test_a_pending_question_does_not_capture_interrupting_categories(category, route):
    state = {"message_category": category, "pending_question": PENDING, "next_flow": "customer"}
    assert route_by_category(state) == route


def test_the_interrupting_categories_are_a_named_constant():
    from src.graphs.main_graph import INTERRUPTING_CATEGORIES

    assert INTERRUPTING_CATEGORIES == {
        "menu_inquiry",
        "business_inquiry",
        "customer_complaint",
        "order_inquiry",
    }


def test_a_pending_question_without_a_known_next_flow_goes_to_fallback():
    for next_flow in ("", None, "nowhere"):
        state = {"message_category": "greeting", "pending_question": PENDING, "next_flow": next_flow}
        assert route_by_category(state) == "fallback"
    assert route_by_category({"message_category": "greeting", "pending_question": PENDING}) == "fallback"


def test_no_pending_question_means_next_flow_is_ignored():
    state = {"message_category": "greeting", "pending_question": None, "next_flow": "customer"}
    assert route_by_category(state) == "respond"


def test_a_new_order_from_an_unknown_customer_starts_the_customer_flow():
    assert route_by_category({"message_category": "new_order"}) == "customer"
    assert route_by_category({"message_category": "new_order", "customer_id": None}) == "customer"


def test_a_new_order_from_a_known_customer_goes_to_the_menu_as_before():
    assert route_by_category({"message_category": "new_order", "customer_id": 5}) == "menu"


def test_customer_flow_is_wired_into_main_graph():
    graph = MainGraph().graph.get_graph()
    assert "customer" in graph.nodes
    edges = {(e.source, e.target) for e in graph.edges}
    assert ("categorize", "customer") in edges
    assert ("customer", "__end__") in edges


def test_subgraph_is_wired_into_main_graph():
    graph = MainGraph().graph.get_graph()
    assert "business_inquiry" in graph.nodes
    edges = {(e.source, e.target) for e in graph.edges}
    assert ("categorize", "business_inquiry") in edges
    assert ("categorize", "respond") in edges
    assert ("business_inquiry", "repeat_pending") in edges


def test_menu_and_fallback_are_wired_into_main_graph():
    graph = MainGraph().graph.get_graph()
    assert "menu" in graph.nodes
    assert "fallback" in graph.nodes
    edges = {(e.source, e.target) for e in graph.edges}
    assert ("categorize", "menu") in edges
    assert ("menu", "repeat_pending") in edges
    assert ("categorize", "fallback") in edges
    assert ("fallback", "repeat_pending") in edges
    assert ("respond", "repeat_pending") in edges
    assert ("repeat_pending", "__end__") in edges
    assert ("customer", "__end__") in edges  # the customer flow asks its own questions


@pytest.mark.parametrize("category", ["order_change", "confirmation"])
def test_order_actions_get_the_fixed_reply_without_a_model_call(monkeypatch, category):
    def no_model(state):
        raise AssertionError("respond must not run")

    graph = _build_graph(monkeypatch, category)
    monkeypatch.setitem(NODES, "respond", no_model)
    graph = MainGraph().graph
    result = graph.invoke({"messages": [("user", "sí, confirmo")]})

    assert result["messages"][-1].content == "Todavía no tomo pedidos por aquí, así que no hay ningún pedido registrado."
    assert sum(isinstance(m, AIMessage) for m in result["messages"]) == 1
    edges = {(e.source, e.target) for e in graph.get_graph().edges}
    assert ("order_unavailable", "repeat_pending") in edges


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

    assert not result.get("current_flow")
    assert result["retrieved_context"] == "Horario: 9am-10pm"
    assert result["messages"][-1].content == "Abrimos a las 9am."
    assert all(m.content != "generic response" for m in result["messages"])


def test_other_message_skips_subgraph(monkeypatch):
    graph = _build_graph(monkeypatch, "greeting")
    result = graph.invoke({"messages": [("user", "Hola")]})

    assert result.get("current_flow") != "business_inquiry"
    assert result["messages"][-1].content == "generic response"


def test_the_reset_runs_before_anything_reads_the_history():
    edges = {(e.source, e.target) for e in MainGraph().graph.get_graph().edges}
    assert ("add_message", "soft_reset") in edges
    assert ("soft_reset", "should_compact") in edges


def test_the_categorizer_is_told_a_bare_yes_is_never_a_new_order():
    from src.prompts import MESSAGE_CATEGORIZER_PROMPT

    assert "always confirmation, never new_order" in MESSAGE_CATEGORIZER_PROMPT


def test_the_categorizer_is_told_a_cancellation_is_an_order_change():
    from src.prompts import MESSAGE_CATEGORIZER_PROMPT

    assert "is also order_change, never decline" in MESSAGE_CATEGORIZER_PROMPT


def test_order_inquiry_is_a_declared_category_and_in_the_prompt():
    from src.prompts import MESSAGE_CATEGORIZER_PROMPT
    from src.structured_outputs import MessageCategory

    assert MessageCategory.order_inquiry.value == "order_inquiry"
    assert "**order_inquiry**" in MESSAGE_CATEGORIZER_PROMPT


@pytest.mark.parametrize(
    ("last_order", "expected"),
    [
        (None, "Todavía no tomo pedidos por aquí, así que no hay ningún pedido registrado."),
        ("1 doble queso", "Tu pedido ya quedó registrado. Desde aquí no puedo cambiarlo, cancelarlo ni consultar su estado."),
    ],
)
def test_an_order_status_question_gets_a_fixed_reply_without_any_model(monkeypatch, last_order, expected):
    def no_model(*args, **kwargs):
        raise AssertionError("no model may answer a status question")

    monkeypatch.setattr(rag_node_module, "retrieve_context", no_model)
    monkeypatch.setattr(rag_node_module, "ChatOpenAI", no_model)
    graph = _build_graph(monkeypatch, "order_inquiry")
    monkeypatch.setitem(NODES, "respond", no_model)
    graph = MainGraph().graph
    state = {"messages": [("user", "¿ya viene mi pedido?")]}
    if last_order:
        state["last_order"] = last_order

    result = graph.invoke(state)

    assert result["messages"][-1].content == expected
