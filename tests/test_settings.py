import pytest

from src.settings import SettingsError, load_settings


def test_valid_settings(monkeypatch):
    monkeypatch.setenv("REMY_API_URL", "http://localhost:8000/")
    monkeypatch.setenv("BUSINESS_ID", "7")
    settings = load_settings()
    assert settings.business_id == 7
    assert isinstance(settings.business_id, int)
    assert settings.remy_api_url == "http://localhost:8000"


@pytest.mark.parametrize("value", [None, "", "  ", "abc", "0", "-3", "1.5"])
def test_bad_business_id_names_the_variable(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("BUSINESS_ID", raising=False)
    else:
        monkeypatch.setenv("BUSINESS_ID", value)
    with pytest.raises(SettingsError, match="BUSINESS_ID"):
        load_settings()


@pytest.mark.parametrize("value", [None, "", "  "])
def test_bad_remy_api_url_names_the_variable(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("REMY_API_URL", raising=False)
    else:
        monkeypatch.setenv("REMY_API_URL", value)
    with pytest.raises(SettingsError, match="REMY_API_URL"):
        load_settings()
