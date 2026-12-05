import asyncio
import importlib

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import add_messages

from src import prompts
from src.graphs.main_graph import MainGraph
from src.nodes import NODES
from src.nodes.repeat_pending_node import repeat_pending_node
from src.structured_outputs import ExtractedName
from tests.fakes import dish, make_recording_llm, menu

answer_module = importlib.import_module("src.nodes.answer_menu_node")
rag_module = importlib.import_module("src.nodes.rag_answer_node")
customer_nodes = importlib.import_module("src.nodes.customer_nodes")

QUESTION = {"key": "customer_name", "text": prompts.ASK_NAME_MESSAGE, "attempts": 0}
THREAD = {"configurable": {"thread_id": "t-repeat"}}


def test_registered_in_nodes():
    assert NODES["repeat_pending"] is repeat_pending_node


# ---- the node on its own ----------------------------------------------------------------------


def test_the_pending_question_is_added_to_the_last_ai_message_in_place():
    history = [HumanMessage(content="¿cuánto cuesta?", id="h1"), AIMessage(content="Cuesta 150.50.", id="a1")]
    update = repeat_pending_node({"messages": history, "pending_question": QUESTION})

    merged = add_messages(history, update["messages"])
    assert len(merged) == 2  # replaced, not appended: remy_api sends Telegram only the last AI message
    assert merged[-1].id == "a1"
    assert merged[-1].content == f"Cuesta 150.50.\n\n{prompts.ASK_NAME_MESSAGE}"


@pytest.mark.parametrize("pending", [None, {}])
def test_with_nothing_pending_state_is_untouched(pending):
    history = [AIMessage(content="Hola", id="a1")]
    assert repeat_pending_node({"messages": history, "pending_question": pending}) == {}
    assert repeat_pending_node({"messages": history}) == {}


def test_a_last_message_that_is_not_ai_is_untouched():
    assert repeat_pending_node({"messages": [HumanMessage(content="hola", id="h1")], "pending_question": QUESTION}) == {}
    assert repeat_pending_node({"messages": [], "pending_question": QUESTION}) == {}


def test_a_last_ai_message_without_an_id_is_untouched():
    # it could not be replaced, so adding it would send two messages
    assert repeat_pending_node({"messages": [AIMessage(content="Hola")], "pending_question": QUESTION}) == {}
    assert repeat_pending_node({"messages": [AIMessage(content="Hola", id=None)], "pending_question": QUESTION}) == {}


def test_a_pending_question_without_text_is_untouched():
    history = [AIMessage(content="Hola", id="a1")]
    assert repeat_pending_node({"messages": history, "pending_question": {"key": "x"}}) == {}


# ---- through the whole agent ------------------------------------------------------------------


class FakeNameExtractor:
    async def ainvoke(self, inputs):
        return ExtractedName(name={"Ana": "Ana"}.get(str(inputs["message"]).strip()))


class _FakeLLM:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, prompt_value, *args, **kwargs):
        return AIMessage(content="Abrimos a las 9am.")


def build(monkeypatch, categories):
    script = iter(categories)
    monkeypatch.setitem(NODES, "categorize", lambda state: {"message_category": next(script)})
    monkeypatch.setattr(customer_nodes, "name_extractor", lambda: FakeNameExtractor())
    return MainGraph(checkpointer=InMemorySaver()).graph


def say(app, text):
    return asyncio.run(app.ainvoke({"messages": [("user", text)]}, THREAD))


def ai_messages(result):
    return [m for m in result["messages"] if isinstance(m, AIMessage)]


def test_a_menu_interruption_gets_one_message_with_the_answer_and_the_question(monkeypatch, fake_remy_api):
    fake_remy_api.menus = [menu(1, "Hamburguesas", business_id=7)]
    fake_remy_api.dishes = [dish(1, 1, "Doble queso", price="150.50")]
    monkeypatch.setattr(answer_module, "ChatOpenAI", make_recording_llm("La doble queso cuesta 150.50."))
    app = build(monkeypatch, ["new_order", "menu_inquiry", "greeting"])

    first = say(app, "quiero una hamburguesa")
    assert [m.content for m in ai_messages(first)] == [prompts.ASK_NAME_MESSAGE]

    result = say(app, "¿cuánto cuesta la doble queso?")
    assert len(ai_messages(result)) == 2  # one message more than before, not two
    assert result["messages"][-1].content == f"La doble queso cuesta 150.50.\n\n{prompts.ASK_NAME_MESSAGE}"

    state = app.get_state(THREAD).values  # the interruption leaves the flow where it was
    assert state["pending_question"] == QUESTION
    assert state["next_flow"] == "customer"
    assert state["current_flow"] == "customer"
    assert state["customer_draft"] == {}

    # and the next reply is the name
    assert result["messages"][-1].id is not None
    assert say(app, "Ana")["messages"][-1].content == prompts.ASK_PHONE_MESSAGE


def test_a_business_inquiry_interruption_gets_the_question_too(monkeypatch, fake_remy_api):
    monkeypatch.setattr(rag_module, "retrieve_context", lambda q: "Horario: 9am-10pm")
    monkeypatch.setattr(rag_module, "ChatOpenAI", _FakeLLM)
    app = build(monkeypatch, ["new_order", "business_inquiry"])
    say(app, "quiero una hamburguesa")

    result = say(app, "¿a qué hora abren?")

    assert result["messages"][-1].content == f"Abrimos a las 9am.\n\n{prompts.ASK_NAME_MESSAGE}"
    assert app.get_state(THREAD).values["current_flow"] == "customer"


def test_a_complaint_interruption_gets_the_question_too(monkeypatch, fake_remy_api):
    monkeypatch.setitem(NODES, "respond", lambda state: {"messages": [AIMessage(content="Lamentamos lo ocurrido.")]})
    app = build(monkeypatch, ["new_order", "customer_complaint"])
    say(app, "quiero una hamburguesa")

    result = say(app, "la última vez llegó frío")

    assert result["messages"][-1].content == f"Lamentamos lo ocurrido.\n\n{prompts.ASK_NAME_MESSAGE}"


def test_the_customer_flow_does_not_repeat_its_own_question(monkeypatch, fake_remy_api):
    app = build(monkeypatch, ["new_order", "greeting"])
    first = say(app, "quiero una hamburguesa")
    second = say(app, "Ana")
    assert first["messages"][-1].content == prompts.ASK_NAME_MESSAGE
    assert second["messages"][-1].content == prompts.ASK_PHONE_MESSAGE  # not followed by a repeat


def test_without_a_pending_question_a_menu_answer_is_left_as_it_is(monkeypatch, fake_remy_api):
    fake_remy_api.menus = [menu(1, "Hamburguesas", business_id=7)]
    fake_remy_api.dishes = [dish(1, 1, "Doble queso", price="150.50")]
    monkeypatch.setattr(answer_module, "ChatOpenAI", make_recording_llm("La doble queso cuesta 150.50."))
    app = build(monkeypatch, ["menu_inquiry"])

    result = say(app, "¿cuánto cuesta la doble queso?")

    assert result["messages"][-1].content == "La doble queso cuesta 150.50."


def test_a_second_interruption_does_not_stack_the_question(monkeypatch, fake_remy_api):
    monkeypatch.setattr(rag_module, "retrieve_context", lambda q: "Horario")
    monkeypatch.setattr(rag_module, "ChatOpenAI", _FakeLLM)
    app = build(monkeypatch, ["new_order", "business_inquiry", "business_inquiry"])
    say(app, "quiero una hamburguesa")
    say(app, "¿a qué hora abren?")

    result = say(app, "¿y cierran tarde?")

    assert result["messages"][-1].content == f"Abrimos a las 9am.\n\n{prompts.ASK_NAME_MESSAGE}"
    assert result["messages"][-1].content.count(prompts.ASK_NAME_MESSAGE) == 1
