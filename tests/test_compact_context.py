import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.graphs.main_graph import MainGraph
from src.nodes import NODES
from src.nodes import compact_context as cc
from src.state import MainState

LONG = "x" * 600  # about 150 tokens per message, so 40 turns is well over the limit


def convo(turns: int, text: str = LONG) -> list:
    messages = []
    for i in range(turns):
        messages.append(HumanMessage(content=f"{i} {text}", id=f"h{i}"))
        messages.append(AIMessage(content=f"r{i} {text}", id=f"a{i}"))
    return messages


@pytest.fixture
def fake_summary(monkeypatch):
    calls = []

    def summarize(previous, messages):
        calls.append((previous, list(messages)))
        return "  RESUMEN  "

    monkeypatch.setattr(cc, "_summarize", summarize)
    return calls


def test_registered_in_nodes():
    assert NODES["should_compact"] is cc.compact_context_node


def test_under_the_limit_does_nothing(fake_summary):
    assert cc.compact_context_node({"messages": convo(3)}) == {}
    assert fake_summary == []


def test_no_messages_does_nothing(fake_summary):
    assert cc.compact_context_node({"messages": []}) == {}
    assert cc.compact_context_node({}) == {}


def test_over_the_limit_removes_old_messages_and_stores_the_summary(fake_summary):
    messages = convo(40)
    result = cc.compact_context_node({"messages": messages})

    removed = [m.id for m in result["messages"]]
    assert all(isinstance(m, RemoveMessage) for m in result["messages"])
    assert removed == [m.id for m in messages[:-6]]  # the last 6 are kept
    assert result["conversation_summary"] == "RESUMEN"  # stripped
    assert fake_summary[0][0] == ""  # no previous summary yet
    assert [m.id for m in fake_summary[0][1]] == removed  # summarized exactly what was removed


def test_kept_messages_start_with_a_user_message(fake_summary):
    messages = convo(40)
    messages.append(AIMessage(content="extra", id="extra"))  # odd length: 6th from the end is an AI message
    result = cc.compact_context_node({"messages": messages})
    kept = [m for m in messages if m.id not in {r.id for r in result["messages"]}]
    assert isinstance(kept[0], HumanMessage)


def test_previous_summary_is_passed_on_and_counts_toward_the_limit(fake_summary):
    result = cc.compact_context_node({"messages": convo(40), "conversation_summary": "ANTES"})
    assert fake_summary[0][0] == "ANTES"
    assert result["conversation_summary"] == "RESUMEN"


def test_summary_alone_can_push_a_short_chat_over_the_limit(fake_summary):
    huge_summary = "y" * 60_000
    result = cc.compact_context_node(
        {"messages": convo(5), "conversation_summary": huge_summary}
    )
    assert result["messages"]  # 10 messages, cut leaves the last 6


def test_summarizer_failure_keeps_every_message(monkeypatch):
    def boom(previous, messages):
        raise RuntimeError("model down")

    monkeypatch.setattr(cc, "_summarize", boom)
    assert cc.compact_context_node({"messages": convo(40)}) == {}


@pytest.mark.parametrize("empty", ["", "   ", "\n"])
def test_empty_summary_keeps_every_message(monkeypatch, empty):
    monkeypatch.setattr(cc, "_summarize", lambda previous, messages: empty)
    assert cc.compact_context_node({"messages": convo(40)}) == {}


def test_messages_without_ids_are_never_removed(fake_summary):
    messages = convo(40)
    messages[3].id = None
    assert cc.compact_context_node({"messages": messages}) == {}
    assert fake_summary == []


def test_state_keeps_the_summary_and_drops_the_old_messages(fake_summary):
    """The summary must be a MainState key, or LangGraph silently drops it."""
    assert "conversation_summary" in MainState.__annotations__

    workflow = StateGraph(MainState)
    workflow.add_node("compact", cc.compact_context_node)
    workflow.add_edge(START, "compact")
    workflow.add_edge("compact", END)
    app = workflow.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t-compact"}}

    result = app.invoke({"messages": convo(40)}, config)

    assert result["conversation_summary"] == "RESUMEN"
    assert len(result["messages"]) == 6
    # and it is still there on the next turn of the same thread
    assert app.get_state(config).values["conversation_summary"] == "RESUMEN"


def test_main_graph_runs_compaction_on_every_new_message():
    graph = MainGraph().graph.get_graph()
    assert "should_compact" in graph.nodes
    edges = {(e.source, e.target) for e in graph.edges}
    assert ("add_message", "soft_reset") in edges
    assert ("soft_reset", "should_compact") in edges
    assert ("should_compact", "categorize") in edges
    assert ("add_message", "categorize") not in edges


def _build_graph(monkeypatch):
    monkeypatch.setitem(NODES, "categorize", lambda state: {"message_category": "greeting"})
    monkeypatch.setitem(
        NODES, "respond", lambda state: {"messages": [AIMessage(content="generic response")]}
    )
    return MainGraph().graph


def test_short_message_goes_through_without_compaction(monkeypatch, fake_summary):
    graph = _build_graph(monkeypatch)
    result = asyncio.run(graph.ainvoke({"messages": [("user", "hola")]}))
    assert result["messages"][-1].content == "generic response"
    assert fake_summary == []


def test_long_conversation_is_compacted_before_it_is_categorized(monkeypatch, fake_summary):
    seen = {}

    def categorize(state):
        seen["messages"] = len(state["messages"])
        seen["summary"] = state.get("conversation_summary")
        return {"message_category": "greeting"}

    monkeypatch.setitem(NODES, "categorize", categorize)
    monkeypatch.setitem(
        NODES, "respond", lambda state: {"messages": [AIMessage(content="generic response")]}
    )
    graph = MainGraph().graph

    history = convo(40)
    result = asyncio.run(graph.ainvoke({"messages": history + [HumanMessage(content="hola", id="new")]}))

    assert fake_summary  # the summarizer ran
    assert seen["summary"] == "RESUMEN"  # categorize already sees the summary
    assert seen["messages"] < len(history)  # and a shorter history
    assert result["messages"][-1].content == "generic response"
