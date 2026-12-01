import importlib

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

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


def test_without_a_summary_the_model_gets_the_messages_as_before(monkeypatch):
    messages = [HumanMessage(content="hola", id="1")]
    result, sent = _run(monkeypatch, {"messages": messages})
    assert sent == messages
    assert result["messages"][0].content == "respuesta"


def test_with_a_summary_it_goes_first_as_a_system_message(monkeypatch):
    messages = [HumanMessage(content="¿y mi pedido?", id="1")]
    _, sent = _run(monkeypatch, {"messages": messages, "conversation_summary": "Pidió una clásica"})

    assert isinstance(sent[0], SystemMessage)
    assert "Pidió una clásica" in sent[0].content
    assert sent[1:] == messages


def test_an_empty_summary_adds_nothing(monkeypatch):
    messages = [HumanMessage(content="hola", id="1")]
    _, sent = _run(monkeypatch, {"messages": messages, "conversation_summary": ""})
    assert sent == messages


def test_the_summary_is_not_added_to_the_state_messages(monkeypatch):
    messages = [HumanMessage(content="hola", id="1")]
    result, _ = _run(monkeypatch, {"messages": messages, "conversation_summary": "resumen"})
    assert all(not isinstance(m, SystemMessage) for m in result["messages"])
