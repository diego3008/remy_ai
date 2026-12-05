import asyncio
import importlib
import json

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from src import prompts
from src.graphs.customer_graph import CustomerGraph
from src.structured_outputs import ExtractedName
from tests.fakes import customer

nodes = importlib.import_module("src.nodes.customer_nodes")

PHONE = "+528112345678"
THREAD = {"configurable": {"thread_id": "t-customer"}}


class FakeNameExtractor:
    """Reads names from a fixed table; any other message has no name."""

    def __init__(self, names: dict):
        self.names = names

    async def ainvoke(self, inputs):
        return ExtractedName(name=self.names.get(str(inputs["message"]).strip()))


@pytest.fixture
def app(monkeypatch):
    names = {"Soy Carlos, hola": "Carlos", "Ana": "Ana", "Carlos": "Carlos"}
    monkeypatch.setattr(nodes, "name_extractor", lambda: FakeNameExtractor(names))
    return CustomerGraph(checkpointer=InMemorySaver()).graph


def say(app, text, config=THREAD):
    return asyncio.run(app.ainvoke({"messages": [("user", text)]}, config))


def last(result) -> str:
    assert isinstance(result["messages"][-1], AIMessage)
    return result["messages"][-1].content


def state(app, config=THREAD) -> dict:
    return app.get_state(config).values


def ai_count(result) -> int:
    return sum(isinstance(m, AIMessage) for m in result["messages"])


def to_phone_question(app):
    say(app, "quiero una hamburguesa")
    return say(app, "Soy Carlos, hola")


# ---- asking -----------------------------------------------------------------------------------


def test_first_message_asks_the_name(app):
    result = say(app, "quiero una hamburguesa")
    assert last(result) == prompts.ASK_NAME_MESSAGE
    assert ai_count(result) == 1
    values = state(app)
    assert values["pending_question"] == {
        "key": "customer_name",
        "text": prompts.ASK_NAME_MESSAGE,
        "attempts": 0,
    }
    assert values["next_flow"] == "customer"
    assert values["current_flow"] == "customer"
    assert values["customer_draft"] == {}


def test_a_name_reply_stores_the_name_and_asks_the_phone(app):
    result = to_phone_question(app)
    assert last(result) == prompts.ASK_PHONE_MESSAGE
    assert ai_count(result) == 2
    values = state(app)
    assert values["customer_draft"] == {"name": "Carlos"}
    assert values["pending_question"]["key"] == "customer_phone"
    assert values["pending_question"]["attempts"] == 0
    assert values["next_flow"] == "customer"
    assert values["current_flow"] == "customer"


# ---- replies that do not fit ------------------------------------------------------------------


def test_a_reply_without_a_name_repeats_the_question(app, fake_remy_api):
    say(app, "quiero una hamburguesa")
    result = say(app, "sí")
    assert prompts.ASK_NAME_MESSAGE in last(result)
    assert last(result) == prompts.NAME_NOT_UNDERSTOOD_MESSAGE
    assert state(app)["customer_draft"] == {}
    assert state(app)["pending_question"]["attempts"] == 1
    assert fake_remy_api.requests == []


def test_an_invalid_phone_repeats_the_question_without_calling_remy_api(app, fake_remy_api):
    to_phone_question(app)
    result = say(app, "81 1234")
    assert last(result) == prompts.INVALID_PHONE_MESSAGE
    assert state(app)["customer_draft"] == {"name": "Carlos"}
    assert state(app)["pending_question"]["attempts"] == 1
    assert fake_remy_api.requests == []


def test_three_repeats_then_the_fourth_failure_gives_up_on_the_phone(app, fake_remy_api):
    to_phone_question(app)
    for expected_attempts in (1, 2, 3):
        result = say(app, "no sé")
        assert last(result) == prompts.INVALID_PHONE_MESSAGE
        assert state(app)["pending_question"]["attempts"] == expected_attempts

    result = say(app, "no sé")
    assert last(result) == prompts.GIVE_UP_MESSAGE
    values = state(app)
    assert values["pending_question"] is None
    assert values["next_flow"] == ""
    assert values["current_flow"] == ""
    assert values["customer_draft"] == {"name": "Carlos"}  # kept, so resuming only asks the phone
    assert values.get("customer_id") is None
    assert fake_remy_api.requests == []


def test_three_repeats_then_the_fourth_failure_gives_up_on_the_name(app):
    say(app, "quiero una hamburguesa")
    for _ in range(3):
        assert last(say(app, "sí")) == prompts.NAME_NOT_UNDERSTOOD_MESSAGE
    assert last(say(app, "sí")) == prompts.GIVE_UP_MESSAGE
    assert state(app)["pending_question"] is None
    assert state(app)["customer_draft"] == {}


def test_after_giving_up_the_next_order_asks_only_for_what_is_missing(app):
    to_phone_question(app)
    for _ in range(4):
        say(app, "no sé")
    result = say(app, "quiero una hamburguesa")  # a new order starts the flow again
    assert last(result) == prompts.ASK_PHONE_MESSAGE
    assert state(app)["pending_question"]["attempts"] == 0
    assert state(app)["customer_draft"] == {"name": "Carlos"}


def test_a_valid_reply_resets_the_attempts_for_the_next_question(app):
    say(app, "quiero una hamburguesa")
    say(app, "sí")  # one failed attempt on the name
    say(app, "Carlos")
    assert state(app)["pending_question"]["key"] == "customer_phone"
    assert state(app)["pending_question"]["attempts"] == 0


# ---- creating the customer --------------------------------------------------------------------


def test_a_valid_phone_creates_the_customer_and_clears_the_flow(app, fake_remy_api):
    to_phone_question(app)
    result = say(app, "81 1234 5678")

    assert last(result) == prompts.CUSTOMER_CREATED_MESSAGE.format(name="Carlos")
    assert ai_count(result) == 3
    values = state(app)
    assert values["customer_id"] == 1
    assert values["pending_question"] is None
    assert values["next_flow"] == ""
    assert values["current_flow"] == ""
    assert values["customer_draft"] == {}

    assert [r.method for r in fake_remy_api.requests] == ["GET", "POST"]
    posted = json.loads(fake_remy_api.requests[1].content)
    assert posted == {"business_id": 7, "phone": PHONE, "name": "Carlos"}
    assert fake_remy_api.customers[0]["phone"] == PHONE


def test_an_existing_phone_reuses_that_customer_and_keeps_its_name(app, fake_remy_api):
    fake_remy_api.customers = [customer(5, PHONE, name="Ana María")]
    to_phone_question(app)
    result = say(app, "8112345678")

    assert last(result) == prompts.PHONE_ALREADY_REGISTERED_MESSAGE
    assert "Ana" not in last(result)  # the stored name is never revealed
    assert state(app)["customer_id"] == 5
    assert [r.method for r in fake_remy_api.requests] == ["GET"]  # no POST and no PATCH
    assert fake_remy_api.customers[0]["name"] == "Ana María"  # unchanged
    assert state(app)["pending_question"] is None


def test_a_race_that_ends_in_409_reads_the_customer_again(app, fake_remy_api):
    to_phone_question(app)
    original = fake_remy_api.handler

    def handler(request):
        response = original(request)
        if request.method == "GET" and not fake_remy_api.customers:
            # someone else registers the same phone right after our lookup found nothing
            fake_remy_api.customers.append(customer(9, PHONE, name="Otra persona"))
        return response

    fake_remy_api.handler = handler
    result = say(app, "8112345678")

    assert last(result) == prompts.PHONE_ALREADY_REGISTERED_MESSAGE
    assert state(app)["customer_id"] == 9
    assert [r.method for r in fake_remy_api.requests] == ["GET", "POST", "GET"]


# ---- remy_api fails ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure", ["500", "timeout", "404"])
def test_a_failed_save_keeps_the_draft_and_the_next_message_retries(app, fake_remy_api, failure):
    to_phone_question(app)
    if failure == "500":
        fake_remy_api.status = 500
    elif failure == "timeout":
        fake_remy_api.timeout = True
    else:
        fake_remy_api.businesses = set()  # remy_api: 404 Businesses N not found

    result = say(app, "8112345678")
    assert last(result) == prompts.SAVE_FAILED_MESSAGE
    values = state(app)
    assert values["customer_draft"] == {"name": "Carlos", "phone": PHONE}
    assert values["pending_question"]["key"] == "customer_save"
    assert values["pending_question"]["attempts"] == 1
    assert values["current_flow"] == "customer"
    assert values.get("customer_id") is None

    # remy_api recovers; any reply to "¿lo intentamos de nuevo?" retries the save
    fake_remy_api.status = 200
    fake_remy_api.timeout = False
    fake_remy_api.businesses = {7}
    result = say(app, "sí")
    assert last(result) == prompts.CUSTOMER_CREATED_MESSAGE.format(name="Carlos")
    assert state(app)["customer_id"] == 1
    assert state(app)["pending_question"] is None
    assert state(app)["customer_draft"] == {}


def test_a_save_that_keeps_failing_gives_up_after_three_retries(app, fake_remy_api):
    to_phone_question(app)
    fake_remy_api.status = 500
    say(app, "8112345678")  # first failure
    for expected in (2, 3, 4):
        result = say(app, "sí")
        if expected < 4:
            assert last(result) == prompts.SAVE_FAILED_MESSAGE
            assert state(app)["pending_question"]["attempts"] == expected
    assert last(result) == prompts.GIVE_UP_MESSAGE
    assert state(app)["pending_question"] is None
    assert state(app)["customer_draft"] == {"name": "Carlos", "phone": PHONE}  # kept

    # a later order finds the complete draft and saves without asking again
    fake_remy_api.status = 200
    result = say(app, "quiero una hamburguesa")
    assert last(result) == prompts.CUSTOMER_CREATED_MESSAGE.format(name="Carlos")
    assert state(app)["customer_id"] == 1


# ---- small things -----------------------------------------------------------------------------


def test_one_ai_message_per_turn(app):
    for text, expected in (("hola", 1), ("Carlos", 2), ("123", 3), ("8112345678", 4)):
        assert ai_count(say(app, text)) == expected


def test_the_name_extractor_failing_counts_as_not_understood(app, monkeypatch):
    class Boom:
        async def ainvoke(self, inputs):
            raise RuntimeError("model down")

    monkeypatch.setattr(nodes, "name_extractor", lambda: Boom())
    say(app, "quiero una hamburguesa")
    assert last(say(app, "Ana")) == prompts.NAME_NOT_UNDERSTOOD_MESSAGE
    assert state(app)["pending_question"]["attempts"] == 1


def test_the_default_country_code_setting_is_used(app, fake_remy_api, monkeypatch):
    monkeypatch.setenv("DEFAULT_COUNTRY_CODE", "1")
    to_phone_question(app)
    say(app, "5551234567")
    assert fake_remy_api.customers[0]["phone"] == "+15551234567"


def test_messages_are_registered():
    for name in (
        "ASK_NAME_MESSAGE",
        "ASK_PHONE_MESSAGE",
        "NAME_NOT_UNDERSTOOD_MESSAGE",
        "INVALID_PHONE_MESSAGE",
        "CUSTOMER_CREATED_MESSAGE",
        "PHONE_ALREADY_REGISTERED_MESSAGE",
        "SAVE_FAILED_MESSAGE",
        "GIVE_UP_MESSAGE",
    ):
        assert isinstance(getattr(prompts, name), str) and getattr(prompts, name)
    assert "{name}" in prompts.CUSTOMER_CREATED_MESSAGE
    assert prompts.ASK_NAME_MESSAGE in prompts.NAME_NOT_UNDERSTOOD_MESSAGE


def test_the_created_message_has_no_closing_question():
    # Diego approved the wording without the "¿Qué te gustaría ordenar?" line: orders cannot be taken yet.
    assert prompts.CUSTOMER_CREATED_MESSAGE == "Gracias, {name}, ya quedaste registrado."
    assert "?" not in prompts.CUSTOMER_CREATED_MESSAGE
