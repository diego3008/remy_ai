import importlib

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.prompts import RESPOND_PROMPT

respond_module = importlib.import_module("src.nodes.respond_node")


class RecordingChat:
    received: list = []

    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, messages):
        RecordingChat.received.append(list(messages))
        return AIMessage(content="respuesta")


def _run(monkeypatch, state):
    RecordingChat.received = []
    monkeypatch.setattr(respond_module, "ChatOpenAI", RecordingChat)
    result = respond_module.respond_node(state)
    return result, RecordingChat.received[0]


def test_the_model_is_told_it_cannot_handle_orders(monkeypatch):
    _, sent = _run(monkeypatch, {"messages": [HumanMessage(content="¿ya viene mi pedido?", id="1")]})
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == RESPOND_PROMPT
    assert "cannot take, confirm, change or cancel orders" in RESPOND_PROMPT


def test_without_a_summary_the_model_gets_the_instruction_and_the_messages(monkeypatch):
    messages = [HumanMessage(content="hola", id="1")]
    result, sent = _run(monkeypatch, {"messages": messages})
    assert sent[1:] == messages
    assert result["messages"][0].content == "respuesta"


def test_with_a_summary_it_follows_the_instruction_as_a_system_message(monkeypatch):
    messages = [HumanMessage(content="¿y mi pedido?", id="1")]
    _, sent = _run(monkeypatch, {"messages": messages, "conversation_summary": "Pidió una clásica"})

    assert isinstance(sent[1], SystemMessage)
    assert "Pidió una clásica" in sent[1].content
    assert sent[2:] == messages


def test_an_empty_summary_adds_nothing(monkeypatch):
    messages = [HumanMessage(content="hola", id="1")]
    _, sent = _run(monkeypatch, {"messages": messages, "conversation_summary": ""})
    assert sent[1:] == messages


def test_the_summary_is_not_added_to_the_state_messages(monkeypatch):
    messages = [HumanMessage(content="hola", id="1")]
    result, _ = _run(monkeypatch, {"messages": messages, "conversation_summary": "resumen"})
    assert all(not isinstance(m, SystemMessage) for m in result["messages"])
