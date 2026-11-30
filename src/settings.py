import os
from dataclasses import dataclass


class SettingsError(ValueError):
    """A required environment variable is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    remy_api_url: str
    business_id: int


def load_settings() -> Settings:
    """Read and validate the environment. Called when main_graph is imported (startup) and by the nodes."""
    url = (os.environ.get("REMY_API_URL") or "").strip().rstrip("/")
    if not url:
        raise SettingsError("REMY_API_URL is required (base URL of remy_api, e.g. http://localhost:8000)")

    raw_id = (os.environ.get("BUSINESS_ID") or "").strip()
    try:
        business_id = int(raw_id)
    except ValueError:
        raise SettingsError(f"BUSINESS_ID must be a positive integer, got {raw_id!r}") from None
    if business_id <= 0:
        raise SettingsError(f"BUSINESS_ID must be a positive integer, got {business_id}")

    return Settings(remy_api_url=url, business_id=business_id)
