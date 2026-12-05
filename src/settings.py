import os
from dataclasses import dataclass


class SettingsError(ValueError):
    """A required environment variable is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    remy_api_url: str
    business_id: int
    default_country_code: str = "52"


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

    raw_code = (os.environ.get("DEFAULT_COUNTRY_CODE") or "52").strip().lstrip("+")
    if not (raw_code.isascii() and raw_code.isdigit() and 1 <= len(raw_code) <= 3):
        raise SettingsError(
            f"DEFAULT_COUNTRY_CODE must be 1 to 3 digits, such as 52, got {raw_code!r}"
        )

    return Settings(remy_api_url=url, business_id=business_id, default_country_code=raw_code)
