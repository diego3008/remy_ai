import httpx
from pydantic import BaseModel, ValidationError

from src.helpers.url_querystring import build_url_with_model
from src.settings import load_settings

PAGE_SIZE = 200  # remy_api's maximum `limit`
MAX_PAGES = 25
TIMEOUT_SECONDS = 10.0


class RemyApiError(Exception):
    """remy_api could not be reached or answered something unexpected.

    `status` is the HTTP status when remy_api answered, and None for a network failure or timeout.
    """

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class RemyApiConflict(RemyApiError):
    """remy_api answered 409: the row already exists (for a customer, the same business and phone)."""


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
            except httpx.HTTPStatusError as exc:
                raise RemyApiError(f"GET {path} failed: {exc}", status=exc.response.status_code) from exc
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


async def post_json(path: str, body: BaseModel, row_model: type[BaseModel]):
    """POST `body` to a remy_api endpoint and return the created row as `row_model`.

    Fields that are None are left out. Raises RemyApiConflict on 409 and RemyApiError (with `status`)
    on any other failure, including a network error, a timeout or an answer that does not fit `row_model`.
    """
    payload = body.model_dump(mode="json", exclude_none=True)
    async with get_client() as client:
        try:
            response = await client.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise RemyApiError(f"POST {path} failed: {exc}") from exc

    if response.status_code == 409:
        raise RemyApiConflict(f"POST {path} conflict: {response.text[:200]}", status=409)
    if response.status_code >= 400:
        raise RemyApiError(f"POST {path} failed with {response.status_code}", status=response.status_code)
    try:
        return row_model.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        raise RemyApiError(f"POST {path} returned an unexpected body: {exc}") from exc
