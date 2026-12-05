from pydantic import BaseModel


class CustomerFilters(BaseModel):
    """Query parameters of GET /api/v1/customers. remy_api matches `phone` as an exact string."""

    business_id: int
    phone: str | None = None
    limit: int | None = None
    offset: int | None = None


class CustomerCreate(BaseModel):
    """Body of POST /api/v1/customers. `business_id` and `phone` are required by remy_api."""

    business_id: int
    phone: str
    name: str | None = None
    default_address: str | None = None


class CustomerRead(BaseModel):
    id: int
    business_id: int
    phone: str
    name: str | None = None
    default_address: str | None = None
