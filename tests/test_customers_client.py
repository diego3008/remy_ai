import asyncio

import pytest

from src.helpers import helpers
from src.helpers.remy_api_client import RemyApiConflict, RemyApiError, get_all_pages, post_json
from src.models.customer import CustomerCreate, CustomerFilters, CustomerRead
from tests.fakes import customer

PHONE = "+528112345678"


def run(coro):
    return asyncio.run(coro)


def find(phone=PHONE, business_id=7):
    return run(
        get_all_pages("/api/v1/customers", CustomerFilters(business_id=business_id, phone=phone), CustomerRead)
    )


def create(phone=PHONE, name="Ana", business_id=7):
    return run(
        post_json(
            "/api/v1/customers",
            CustomerCreate(business_id=business_id, phone=phone, name=name),
            CustomerRead,
        )
    )


def test_post_is_registered_in_helpers():
    assert helpers["remy_api_post"] is post_json


def test_lookup_url_encodes_the_plus_sign(fake_remy_api):
    find()
    assert fake_remy_api.urls == [
        "/api/v1/customers?business_id=7&phone=%2B528112345678&limit=200&offset=0"
    ]


def test_lookup_finds_the_customer_of_that_business_and_phone(fake_remy_api):
    fake_remy_api.customers = [
        customer(1, PHONE, "Ana", business_id=7),
        customer(2, PHONE, "Otra", business_id=1),
        customer(3, "+528100000000", "Luis", business_id=7),
    ]
    rows = find()
    assert [(c.id, c.name) for c in rows] == [(1, "Ana")]


def test_lookup_without_a_match_is_an_empty_list(fake_remy_api):
    assert find() == []


def test_create_posts_the_complete_data_and_parses_the_row(fake_remy_api):
    created = create()
    assert isinstance(created, CustomerRead)
    assert (created.id, created.business_id, created.phone, created.name) == (1, 7, PHONE, "Ana")

    request = fake_remy_api.requests[0]
    assert request.method == "POST"
    assert request.url.path == "/api/v1/customers"
    import json

    assert json.loads(request.content) == {"business_id": 7, "phone": PHONE, "name": "Ana"}


def test_create_leaves_out_fields_that_are_none(fake_remy_api):
    import json

    run(
        post_json(
            "/api/v1/customers", CustomerCreate(business_id=7, phone=PHONE), CustomerRead
        )
    )
    assert json.loads(fake_remy_api.requests[0].content) == {"business_id": 7, "phone": PHONE}


def test_duplicate_phone_is_a_conflict_error(fake_remy_api):
    create()
    with pytest.raises(RemyApiConflict) as exc:
        create(name="Carlos")
    assert exc.value.status == 409
    assert isinstance(exc.value, RemyApiError)


def test_unknown_business_is_an_error_with_its_status(fake_remy_api):
    with pytest.raises(RemyApiError) as exc:
        create(business_id=999)
    assert exc.value.status == 404
    assert not isinstance(exc.value, RemyApiConflict)


def test_rejected_data_is_an_error_with_its_status(fake_remy_api):
    with pytest.raises(RemyApiError) as exc:
        create(phone="")
    assert exc.value.status == 422


def test_server_error_keeps_its_status(fake_remy_api):
    fake_remy_api.status = 500
    with pytest.raises(RemyApiError) as exc:
        create()
    assert exc.value.status == 500


def test_timeout_has_no_status(fake_remy_api):
    fake_remy_api.timeout = True
    with pytest.raises(RemyApiError) as exc:
        create()
    assert exc.value.status is None


def test_unreadable_answer_is_an_error(fake_remy_api):
    fake_remy_api.body = b"<html>oops</html>"
    # the fake only returns this body for 200 answers, so use the lookup, which also sees it
    with pytest.raises(RemyApiError):
        find()


def test_lookup_error_keeps_its_status(fake_remy_api):
    fake_remy_api.status = 503
    with pytest.raises(RemyApiError) as exc:
        find()
    assert exc.value.status == 503
