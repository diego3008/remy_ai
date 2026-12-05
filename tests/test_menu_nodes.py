import asyncio
import importlib
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.nodes.answer_menu_node import answer_menu_node
from src.nodes.fetch_menu_node import fetch_menu_node
from src.prompts import MENU_ANSWER_PROMPT
from tests.fakes import dish, make_recording_llm, menu


answer_module = importlib.import_module("src.nodes.answer_menu_node")


def run(coro):
    return asyncio.run(coro)


def fetch(fake=None):
    return run(fetch_menu_node({"messages": []}))


def test_dishes_are_grouped_under_their_menu(fake_remy_api):
    fake_remy_api.menus = [menu(1, "Brunch"), menu(2, "Cena")]
    fake_remy_api.dishes = [
        dish(1, 1, "Hot cakes", price="55.50", description="Con miel"),
        dish(2, 2, "Hamburguesa", price="120.00"),
        dish(3, 1, "Huevos", price="70.00"),
    ]
    result = fetch()

    assert result["menu_error"] == ""
    assert [g["menu"] for g in result["menu"]] == ["Brunch", "Cena"]
    brunch = result["menu"][0]["dishes"]
    assert [d["name"] for d in brunch] == ["Hot cakes", "Huevos"]
    assert brunch[0]["price"] == Decimal("55.50")
    assert brunch[0]["description"] == "Con miel"


def test_uses_business_id_from_settings(fake_remy_api, monkeypatch):
    monkeypatch.setenv("BUSINESS_ID", "42")
    fetch()
    assert all("business_id=42" in u for u in fake_remy_api.urls)


def test_empty_menu_is_not_an_error(fake_remy_api):
    result = fetch()
    assert result == {"menu": [], "menu_error": ""}


@pytest.mark.parametrize("failure", ["500", "timeout", "not-json", "missing-name"])
def test_failure_sets_menu_error_and_never_raises(fake_remy_api, failure):
    fake_remy_api.menus = [menu(1, "Brunch")]
    if failure == "500":
        fake_remy_api.status = 500
    elif failure == "timeout":
        fake_remy_api.timeout = True
    elif failure == "not-json":
        fake_remy_api.body = b"oops"
    else:
        bad = dish(1, 1, "x")
        del bad["name"]
        fake_remy_api.dishes = [bad]

    result = fetch()
    assert result["menu"] == []
    assert result["menu_error"]


def test_no_filtering_of_our_own_for_r1(fake_remy_api):
    """remy_api already hides dishes of inactive menus (R-1). remy_ai shows whatever it returns."""
    fake_remy_api.menus = [menu(1, "Brunch")]
    fake_remy_api.dishes = [dish(1, 1, "Hot cakes"), dish(2, 99, "Plato de menu desconocido")]
    result = fetch()

    names = [d["name"] for g in result["menu"] for d in g["dishes"]]
    assert names == ["Hot cakes", "Plato de menu desconocido"]
    assert len(result["menu"]) == 2  # the odd dish is kept under its own heading


def _state(menu_groups, error="", question="¿Qué tienen?"):
    return {
        "messages": [HumanMessage(content=question)],
        "current_message": HumanMessage(content=question),
        "menu": menu_groups,
        "menu_error": error,
    }


GROUPS = [
    {
        "menu": "Brunch",
        "dishes": [
            {"id": 1, "name": "Hot cakes", "description": "Con miel", "price": Decimal("55.50")},
            {"id": 2, "name": "Huevos", "description": None, "price": Decimal("1250.00")},
        ],
    }
]


def test_answer_prompt_has_dishes_and_prices_as_received(monkeypatch):
    llm = make_recording_llm("Tenemos hot cakes.")
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)

    result = run(answer_menu_node(_state(GROUPS, question="¿Qué hay de desayunar?")))

    prompt = llm.prompts[0]
    assert "Brunch" in prompt and "Hot cakes" in prompt and "Con miel" in prompt
    assert "55.50" in prompt and "1250.00" in prompt
    assert "¿Qué hay de desayunar?" in prompt
    assert result["messages"][0].content == "Tenemos hot cakes."
    assert "current_flow" not in result  # a one-shot flow leaves the flow in progress alone


def test_answer_prompt_tells_the_model_the_not_available_rule():
    # R-1, second example: a dish that is not in the list is "not available now".
    assert "not in the list" in MENU_ANSWER_PROMPT
    assert "not available" in MENU_ANSWER_PROMPT
    assert "ONLY" in MENU_ANSWER_PROMPT


def test_answer_prompt_for_empty_menu(monkeypatch):
    llm = make_recording_llm()
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    run(answer_menu_node(_state([])))
    assert "no dishes" in llm.prompts[0].lower()


def test_answer_prompt_on_error_lists_no_dish(monkeypatch):
    llm = make_recording_llm()
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    run(answer_menu_node(_state([], error="remy_api timeout")))
    prompt = llm.prompts[0]
    assert "cannot be checked" in prompt.lower()
    assert "Hot cakes" not in prompt


def test_answer_falls_back_to_last_message_when_current_message_is_blank(monkeypatch):
    llm = make_recording_llm()
    monkeypatch.setattr(answer_module, "ChatOpenAI", llm)
    state = _state(GROUPS, question="¿Cuánto cuestan los huevos?")
    state["current_message"] = ""
    run(answer_menu_node(state))
    assert "¿Cuánto cuestan los huevos?" in llm.prompts[0]


def test_answer_does_not_say_orders_are_blocked_unprompted():
    # Decided: only mention that orders cannot be placed yet if the customer asks to order.
    assert "only if the customer asks to order" in MENU_ANSWER_PROMPT


def test_answer_message_is_an_ai_message(monkeypatch):
    monkeypatch.setattr(answer_module, "ChatOpenAI", make_recording_llm())
    result = run(answer_menu_node(_state(GROUPS)))
    assert isinstance(result["messages"][0], AIMessage)
