import importlib

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src import prompts
from src.nodes import NODES
from tests.test_customer_flow_main import THREAD, build, reply, say, values

soft_reset = importlib.import_module("src.nodes.soft_reset_node").soft_reset_node
respond_module = importlib.import_module("src.nodes.respond_node")

ORDER = "1 hamburguesa doble queso, 2026-12-04 20:15"

OLD = [HumanMessage(content="quiero una doble queso", id="1"), AIMessage(content="Pedido confirmado", id="2")]
NEW = HumanMessage(content="hola", id="3")
LEFTOVERS = {
    "conversation_summary": "pidió una doble queso",
    "retrieved_context": "horario",
    "menu": [{"menu": "Hamburguesas", "dishes": []}],
    "menu_error": "error",
    "current_flow": "customer",
    "next_flow": "customer",
    "pending_question": {"key": "customer_name", "text": "¿Nombre?", "attempts": 1},
    "customer_draft": {"name": "Ana"},
}


def test_nothing_happens_until_an_order_is_completed():
    assert soft_reset({"messages": OLD + [NEW], **LEFTOVERS}) == {}
    assert soft_reset({"messages": OLD + [NEW], "order_completed": False, **LEFTOVERS}) == {}


def test_a_completed_order_clears_the_conversation_and_keeps_the_customer():
    update = soft_reset(
        {"messages": OLD + [NEW], "order_completed": True, "last_order": ORDER, "customer_id": 5, **LEFTOVERS}
    )

    assert [m.id for m in update.pop("messages")] == ["1", "2"]  # removals; the new message stays
    assert update == {
        "conversation_summary": "",
        "retrieved_context": "",
        "menu": [],
        "menu_error": "",
        "current_flow": "",
        "next_flow": "",
        "pending_question": None,
        "customer_draft": {},
        "order_completed": False,
    }  # customer_id and last_order are not touched


def test_the_next_message_after_an_order_starts_clean(monkeypatch, fake_remy_api):
    app = build(monkeypatch, ["new_order", "greeting", "unrelated", "confirmation", "greeting"])
    for text in ("quiero una hamburguesa", "Soy Carlos, hola", "81 1234 5678"):
        say(app, text)
    customer_id = values(app)["customer_id"]

    # what the future order flow will write when it completes an order
    app.update_state(THREAD, {"order_completed": True, "last_order": ORDER})
    result = say(app, "sí, confirmo")

    assert [m.content for m in result["messages"]] == ["sí, confirmo", prompts.ORDER_REGISTERED_MESSAGE]
    state = values(app)
    assert state["customer_id"] == customer_id
    assert state["last_order"] == ORDER
    assert state["order_completed"] is False

    monkeypatch.setattr(respond_module, "ChatOpenAI", RecordingChat)
    assert reply(say(app, "hola")) == "respuesta"
    assert len(values(app)["messages"]) == 4  # reset once, not on every later message


class RecordingChat:
    received: list = []

    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, messages):
        RecordingChat.received = list(messages)
        return AIMessage(content="respuesta")


def test_after_an_order_the_model_is_told_about_it(monkeypatch):
    monkeypatch.setattr(respond_module, "ChatOpenAI", RecordingChat)
    respond_module.respond_node({"messages": [NEW], "last_order": ORDER})

    instruction = RecordingChat.received[0]
    assert isinstance(instruction, SystemMessage)
    assert instruction.content == prompts.RESPOND_AFTER_ORDER_PROMPT.format(last_order=ORDER)
    assert ORDER in instruction.content
    assert "no order exists" not in instruction.content


@pytest.mark.parametrize("category", ["confirmation", "order_change"])
def test_after_an_order_the_fixed_reply_says_it_is_registered(category):
    state = {"messages": [NEW], "message_category": category, "last_order": ORDER}
    reply_text = NODES["order_unavailable"](state)["messages"][0].content
    assert reply_text == "Tu pedido ya quedó registrado. Desde aquí no puedo cambiarlo, cancelarlo ni consultar su estado."


def test_without_an_order_the_fixed_reply_is_unchanged():
    reply_text = NODES["order_unavailable"]({"messages": [NEW]})["messages"][0].content
    assert reply_text == prompts.ORDER_UNAVAILABLE_MESSAGE
