import asyncio

import pytest

from src.helpers import helpers, remy_api_client
from src.helpers.remy_api_client import RemyApiError, get_all_pages
from src.models.menu import DishFilters, DishRead, MenuFilters, MenuRead
from tests.fakes import dish, menu


def run(coro):
    return asyncio.run(coro)


def test_client_is_registered_in_helpers():
    assert helpers["remy_api_get_all"] is get_all_pages


def test_urls_for_menus_and_dishes(fake_remy_api):
    fake_remy_api.menus = [menu(1, "Brunch")]
    fake_remy_api.dishes = [dish(1, 1, "Hot cakes")]
    run(get_all_pages("/api/v1/menus", MenuFilters(business_id=7, is_active=True), MenuRead))
    run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7, is_available=True), DishRead))

    assert fake_remy_api.urls == [
        "/api/v1/menus?business_id=7&is_active=True&limit=200&offset=0",
        "/api/v1/dishes?business_id=7&is_available=True&limit=200&offset=0",
    ]


def test_none_filters_are_left_out(fake_remy_api):
    run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7), DishRead))
    assert "menu_id" not in fake_remy_api.urls[0]
    assert "is_available" not in fake_remy_api.urls[0]


def test_price_is_parsed_as_decimal(fake_remy_api):
    from decimal import Decimal

    fake_remy_api.dishes = [dish(1, 1, "Hot cakes", price="55.50")]
    rows = run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7), DishRead))
    assert rows[0].price == Decimal("55.50")


def test_pages_until_a_short_page(fake_remy_api):
    fake_remy_api.dishes = [dish(i, 1, f"Plato {i}") for i in range(1, 238)]
    rows = run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7), DishRead))
    assert len(rows) == 237
    assert [u.split("offset=")[1] for u in fake_remy_api.urls] == ["0", "200"]


def test_exactly_one_full_page_asks_once_more(fake_remy_api):
    fake_remy_api.dishes = [dish(i, 1, f"Plato {i}") for i in range(1, 201)]
    rows = run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7), DishRead))
    assert len(rows) == 200
    assert [u.split("offset=")[1] for u in fake_remy_api.urls] == ["0", "200"]


def test_stops_at_the_page_cap(fake_remy_api, monkeypatch):
    monkeypatch.setattr(remy_api_client, "MAX_PAGES", 3)
    fake_remy_api.dishes = [dish(i, 1, f"Plato {i}") for i in range(1, 1001)]
    rows = run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7), DishRead))
    assert len(rows) == 600
    assert len(fake_remy_api.requests) == 3


def test_empty_list_is_not_an_error(fake_remy_api):
    assert run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7), DishRead)) == []


@pytest.mark.parametrize("failure", ["500", "timeout", "not-json", "not-a-list", "missing-name"])
def test_failures_raise_one_error_type(fake_remy_api, failure):
    if failure == "500":
        fake_remy_api.status = 500
    elif failure == "timeout":
        fake_remy_api.timeout = True
    elif failure == "not-json":
        fake_remy_api.body = b"<html>oops</html>"
    elif failure == "not-a-list":
        fake_remy_api.body = b'{"detail": "x"}'
    elif failure == "missing-name":
        bad = dish(1, 1, "x")
        del bad["name"]
        fake_remy_api.dishes = [bad]

    with pytest.raises(RemyApiError):
        run(get_all_pages("/api/v1/dishes", DishFilters(business_id=7), DishRead))
