import os

# Settings are validated when main_graph is imported, so they must exist before any test module loads.
os.environ.setdefault("REMY_API_URL", "http://remy-api.test")
os.environ.setdefault("BUSINESS_ID", "7")

import httpx
import pytest

from src.helpers import remy_api_client
from tests.fakes import FakeRemyApi, make_recording_llm


@pytest.fixture
def fake_remy_api(monkeypatch):
    fake = FakeRemyApi()

    def make_client():
        return httpx.AsyncClient(
            transport=httpx.MockTransport(fake.handler), base_url="http://remy-api.test"
        )

    monkeypatch.setattr(remy_api_client, "get_client", make_client)
    return fake


@pytest.fixture
def recording_llm():
    return make_recording_llm()
