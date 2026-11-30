import httpx
from pydantic import BaseModel, ValidationError

from src.helpers.url_querystring import build_url_with_model
from src.settings import load_settings

PAGE_SIZE = 200  # remy_api's maximum `limit`
MAX_PAGES = 25
TIMEOUT_SECONDS = 10.0


class RemyApiError(Exception):
    """remy_api could not be reached or answered something unexpected."""


def get_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=load_settings().remy_api_url, timeout=TIMEOUT_SECONDS)


async def get_all_pages(path: str, filters: BaseModel, row_model: type[BaseModel]) -> list:
    """GET a remy_api list endpoint and page with `offset` until a page has fewer than PAGE_SIZE rows.

    remy_api sends no total count, so a short page is the only end marker. Raises RemyApiError on a
    network failure, a non-2xx status, a body that is not a JSON list, or a row that does not fit `row_model`.
    """
    rows: list = []
    async with get_client() as client:
        for page in range(MAX_PAGES):
            page_filters = filters.model_copy(update={"limit": PAGE_SIZE, "offset": page * PAGE_SIZE})
            url = build_url_with_model(path, page_filters)
            try:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise RemyApiError(f"GET {path} failed: {exc}") from exc
            if not isinstance(data, list):
                raise RemyApiError(f"GET {path} did not return a list")
            try:
                rows.extend(row_model.model_validate(item) for item in data)
            except ValidationError as exc:
                raise RemyApiError(f"GET {path} returned an unexpected row: {exc}") from exc
            if len(data) < PAGE_SIZE:
                break
    return rows
