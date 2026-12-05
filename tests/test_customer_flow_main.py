import asyncio
import importlib

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from src import prompts
from src.graphs.main_graph import MainGraph
from src.nodes import NODES
from src.nodes import message_categorizer as categorizer_module
from src.structured_outputs import ExtractedName
from tests.fakes import dish, make_recording_llm, menu

customer_nodes = importlib.import_module("src.nodes.customer_nodes")
answer_module = importlib.import_module("src.nodes.answer_menu_node")

THREAD = {"configurable": {"thread_id": "t-main"}}


class FakeNameExtractor:
    async def ainvoke(self, inputs):
        names = {"Soy Carlos, hola": "Carlos", "Ana": "Ana"}
        return ExtractedName(name=names.get(str(inputs["message"]).strip()))


def build(monkeypatch, categories):
    """A main graph with a checkpointer, a categorizer that answers from a script, and a fake name reader."""
    script = iter(categories)
    monkeypatch.setitem(NODES, "categorize", lambda state: {"message_category": next(script)})
    monkeypatch.setattr(customer_nodes, "name_extractor", lambda: FakeNameExtractor())
    return MainGraph(checkpointer=InMemorySaver()).graph


def say(app, text):
    return asyncio.run(app.ainvoke({"messages": [("user", text)]}, THREAD))


def values(app):
    return app.get_state(THREAD).values


def reply(result) -> str:
    assert isinstance(result["messages"][-1], AIMessage)
    return result["messages"][-1].content


def test_a_whole_conversation_creates_the_customer(monkeypatch, fake_remy_api):
    app = build(monkeypatch, ["new_order", "greeting", "unrelated"])

    assert reply(say(app, "quiero una hamburguesa")) == prompts.ASK_NAME_MESSAGE
    assert values(app)["pending_question"]["key"] == "customer_name"
    assert values(app)["next_flow"] == "customer"

    # "Soy Carlos, hola" is labelled greeting, but a question is pending, so it is read as the name
    assert reply(say(app, "Soy Carlos, hola")) == prompts.ASK_PHONE_MESSAGE
    assert values(app)["customer_draft"] == {"name": "Carlos"}

    assert reply(say(app, "81 1234 5678")) == prompts.CUSTOMER_CREATED_MESSAGE.format(name="Carlos")
    state = values(app)
    assert state["customer_id"] == 1
    assert state["pending_question"] is None
    assert state["next_flow"] == ""
    assert fake_remy_api.customers[0]["phone"] == "+528112345678"
    assert fake_remy_api.customers[0]["name"] == "Carlos"


def test_a_known_customer_goes_to_the_menu_on_the_next_order(monkeypatch, fake_remy_api):
    fake_remy_api.menus = [menu(1, "Hamburguesas", business_id=7)]
    fake_remy_api.dishes = [dish(1, 1, "Clásica", price="120.00")]
    llm = make_recording_llm("Tenemos la clásica.")
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    app = build(monkeypatch, ["new_order", "greeting", "greeting", "new_order"])

    say(app, "quiero una hamburguesa")
    say(app, "Ana")
    say(app, "8112345678")
    result = say(app, "quiero otra hamburguesa")

    assert reply(result) == "Tenemos la clásica."
    assert "Clásica" in llm.prompts[0]
    assert values(app)["customer_id"] == 1


def test_a_menu_question_while_a_name_is_pending_is_answered_and_the_question_stays(monkeypatch, fake_remy_api):
    fake_remy_api.menus = [menu(1, "Hamburguesas", business_id=7)]
    fake_remy_api.dishes = [dish(1, 1, "Doble queso", price="150.50")]
    llm = make_recording_llm("La doble queso cuesta 150.50.")
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    app = build(monkeypatch, ["new_order", "menu_inquiry", "greeting"])

    say(app, "quiero una hamburguesa")
    result = say(app, "¿cuánto cuesta la doble queso?")
    # the answer, then the question the agent is still waiting on, in the same message
    assert reply(result) == f"La doble queso cuesta 150.50.\n\n{prompts.ASK_NAME_MESSAGE}"

    state = values(app)  # the interruption did not touch the pending question
    assert state["pending_question"]["key"] == "customer_name"
    assert state["next_flow"] == "customer"
    assert state["customer_draft"] == {}

    # and the next reply is still read as the name
    assert reply(say(app, "Ana")) == prompts.ASK_PHONE_MESSAGE


def test_a_new_order_while_the_name_is_pending_is_read_as_a_reply_that_does_not_fit(monkeypatch, fake_remy_api):
    app = build(monkeypatch, ["new_order", "new_order"])
    say(app, "quiero una hamburguesa")
    result = say(app, "quiero dos hamburguesas")
    assert reply(result) == prompts.NAME_NOT_UNDERSTOOD_MESSAGE
    assert values(app)["pending_question"]["attempts"] == 1
    assert fake_remy_api.requests == []


def test_a_categorizer_failure_while_a_question_is_pending_still_reaches_the_customer_flow(monkeypatch, fake_remy_api):
    app = build(monkeypatch, ["new_order", None])
    say(app, "quiero una hamburguesa")
    assert reply(say(app, "Ana")) == prompts.ASK_PHONE_MESSAGE


def test_customer_data_survives_in_the_thread_between_turns(monkeypatch, fake_remy_api):
    app = build(monkeypatch, ["new_order", "greeting"])
    say(app, "quiero una hamburguesa")
    say(app, "Ana")
    snapshot = values(app)
    assert snapshot["customer_draft"] == {"name": "Ana"}
    assert snapshot["pending_question"]["key"] == "customer_phone"


# ---- the categorizer sees the question the agent just asked ------------------------------------


class RecordingCategorizer:
    def __init__(self):
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)

        class Result:
            class category:
                value = "greeting"

        return Result


def run_categorizer(monkeypatch, state):
    recorder = RecordingCategorizer()
    monkeypatch.setattr(categorizer_module, "message_categorizer", lambda: recorder)
    from langchain_core.messages import HumanMessage

    message = HumanMessage(content="Ana")
    categorizer_module.message_categorizer_node(
        {"messages": [message], "current_message": message, **state}
    )
    return recorder.inputs[0]


def test_the_categorizer_prompt_receives_the_pending_question(monkeypatch):
    sent = run_categorizer(monkeypatch, {"pending_question": PENDING_NAME})
    assert sent["pending"] == PENDING_NAME["text"]


def test_the_categorizer_prompt_says_none_when_nothing_is_pending(monkeypatch):
    assert run_categorizer(monkeypatch, {})["pending"] == "None"
    assert run_categorizer(monkeypatch, {"pending_question": None})["pending"] == "None"


def test_the_categorizer_prompt_template_has_a_slot_for_it():
    from src.prompts import MESSAGE_CATEGORIZER_PROMPT

    assert "{pending}" in MESSAGE_CATEGORIZER_PROMPT
    assert "{history}" in MESSAGE_CATEGORIZER_PROMPT and "{message}" in MESSAGE_CATEGORIZER_PROMPT


PENDING_NAME = {"key": "customer_name", "text": prompts.ASK_NAME_MESSAGE, "attempts": 0}
