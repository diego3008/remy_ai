import pytest

from src.helpers.phone import normalize_phone


@pytest.mark.parametrize(
    "typed",
    [
        "8112345678",
        "81 1234 5678",
        "(81) 1234-5678",
        "81.1234.5678",
        "  8112345678  ",
        "+52 81 1234 5678",
        "+528112345678",
        "528112345678",
        "52 81 1234 5678",
    ],
)
def test_valid_numbers_become_e164_with_the_default_country_code(typed):
    assert normalize_phone(typed) == "+528112345678"


@pytest.mark.parametrize(
    "typed",
    [
        "",
        "   ",
        "abc",
        "811234567",  # 9 digits
        "81123456789",  # 11 digits, not starting with the country code
        "+1 555 123 4567",  # another country
        "81 1234 5678 ext 5",  # letters mixed in
        "81x12345678",
        "5281123456789",  # 13 digits
        "+++",
        None,
    ],
)
def test_invalid_numbers_give_none(typed):
    assert normalize_phone(typed) is None


def test_country_code_is_a_parameter():
    assert normalize_phone("5551234567", country_code="1") == "+15551234567"
    assert normalize_phone("+1 555 123 4567", country_code="1") == "+15551234567"
    assert normalize_phone("8112345678", country_code="1") == "+18112345678"
