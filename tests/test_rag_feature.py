"""Tests for the RAG feature (rag_utils + rag_answer_node), written red -> green -> refactor."""
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from src.nodes import rag_answer_node as node_module
from src.nodes.rag_answer_node import rag_answer_node, search_restaurant_info
from src.utils import rag_utils


class FakeLLM:
    """Stands in for ChatOpenAI; records the prompt it receives."""

    def __init__(self, *args, **kwargs):
        FakeLLM.last_prompt = None

    def __call__(self, prompt_value, *args, **kwargs):
        FakeLLM.last_prompt = prompt_value.to_string()
        return AIMessage(content="Our burger costs $10.")


def _patch_llm(monkeypatch):
    monkeypatch.setattr(node_module, "ChatOpenAI", FakeLLM)


# --- rag_utils -------------------------------------------------------------

def test_split_documents_chunks_long_text():
    chunks = rag_utils.split_documents(["word " * 400], chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_build_context_joins_chunks():
    assert rag_utils.build_context(["a", "b"]) == "a\n\nb"


def test_build_context_handles_empty():
    assert rag_utils.build_context([]) == "No relevant context found."


def test_query_collection_returns_documents():
    collection = MagicMock()
    collection.query.return_value = {"documents": [["x", "y"]]}
    assert rag_utils.query_collection(collection, "q", n_results=2) == ["x", "y"]
    collection.query.assert_called_once_with(query_texts=["q"], n_results=2)


def test_add_documents_creates_chunk_ids():
    collection = MagicMock()
    rag_utils.add_documents(collection, ["short doc"], ["doc1"])
    kwargs = collection.add.call_args.kwargs
    assert kwargs["ids"] == ["doc1_chunk_0"]
    assert kwargs["documents"] == ["short doc"]


def test_load_menu_documents_builds_restaurant_and_faq_docs():
    documents, ids, metadatas = rag_utils.load_menu_documents()
    assert ids[0] == "restaurant"
    assert "faq-001" in ids
    assert len(documents) == len(ids) == len(metadatas)
    assert any("horario" in d.lower() for d in documents)


def test_ensure_populated_ingests_when_collection_empty():
    collection = MagicMock()
    collection.count.return_value = 0
    assert rag_utils.ensure_collection_populated(collection) is True
    collection.add.assert_called_once()


def test_ensure_populated_skips_when_collection_has_documents():
    collection = MagicMock()
    collection.count.return_value = 5
    assert rag_utils.ensure_collection_populated(collection) is False
    collection.add.assert_not_called()


def test_retrieve_context_populates_then_queries(monkeypatch):
    collection = MagicMock()
    collection.count.return_value = 0
    collection.query.return_value = {"documents": [["Abrimos a la 1pm"]]}
    monkeypatch.setattr(rag_utils, "get_chroma_client", lambda *a, **k: MagicMock())
    monkeypatch.setattr(rag_utils, "get_or_create_collection", lambda *a, **k: collection)

    assert rag_utils.retrieve_context("horario") == "Abrimos a la 1pm"
    collection.add.assert_called_once()
    collection.query.assert_called_once()


def test_retrieve_context_does_not_ingest_when_populated(monkeypatch):
    collection = MagicMock()
    collection.count.return_value = 11
    collection.query.return_value = {"documents": [["x"]]}
    monkeypatch.setattr(rag_utils, "get_chroma_client", lambda *a, **k: MagicMock())
    monkeypatch.setattr(rag_utils, "get_or_create_collection", lambda *a, **k: collection)

    rag_utils.retrieve_context("horario")
    collection.add.assert_not_called()


# --- tool ------------------------------------------------------------------

def test_tool_delegates_to_retrieve_context(monkeypatch):
    monkeypatch.setattr(node_module, "retrieve_context", lambda q: f"ctx for {q}")
    assert search_restaurant_info.invoke({"query": "burgers"}) == "ctx for burgers"


# --- node ------------------------------------------------------------------

def test_node_answers_using_retrieved_context(monkeypatch):
    monkeypatch.setattr(node_module, "retrieve_context", lambda q: "Burger: $10")
    _patch_llm(monkeypatch)

    result = rag_answer_node(
        {"messages": [HumanMessage(content="How much is the burger?")],
         "current_message": HumanMessage(content="How much is the burger?")}
    )

    assert result["retrieved_context"] == "Burger: $10"
    assert "current_flow" not in result  # a one-shot flow leaves the flow in progress alone
    assert result["messages"][0].content == "Our burger costs $10."
    assert "Burger: $10" in FakeLLM.last_prompt
    assert "How much is the burger?" in FakeLLM.last_prompt


def test_node_falls_back_to_last_message_when_no_current_message(monkeypatch):
    seen = {}
    monkeypatch.setattr(node_module, "retrieve_context", lambda q: seen.setdefault("q", q))
    _patch_llm(monkeypatch)

    rag_answer_node({"messages": [HumanMessage(content="Where are you located?")]})

    assert seen["q"] == "Where are you located?"


def test_node_accepts_plain_string_current_message(monkeypatch):
    seen = {}
    monkeypatch.setattr(node_module, "retrieve_context", lambda q: seen.setdefault("q", q))
    _patch_llm(monkeypatch)

    rag_answer_node({"messages": [], "current_message": "Do you have fries?"})

    assert seen["q"] == "Do you have fries?"
