from decimal import Decimal

from pydantic import BaseModel


class MenuFilters(BaseModel):
    """Query parameters of GET /api/v1/menus."""

    business_id: int
    is_active: bool | None = None
    limit: int | None = None
    offset: int | None = None


class DishFilters(BaseModel):
    """Query parameters of GET /api/v1/dishes."""

    business_id: int
    menu_id: int | None = None
    is_available: bool | None = None
    limit: int | None = None
    offset: int | None = None


class MenuRead(BaseModel):
    id: int
    name: str
    is_active: bool = True


class DishRead(BaseModel):
    """remy_api sends `price` as a JSON string ("55.50"); pydantic parses it to Decimal."""

    id: int
    menu_id: int
    name: str
    description: str | None = None
    price: Decimal
    is_available: bool = True
