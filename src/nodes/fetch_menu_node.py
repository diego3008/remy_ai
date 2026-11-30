from src.helpers import helpers
from src.helpers.remy_api_client import RemyApiError
from src.models.menu import DishFilters, DishRead, MenuFilters, MenuRead
from src.settings import load_settings
from src.state import MenuState

OTHER_MENU_NAME = "Otros"


async def fetch_menu_node(state: MenuState) -> dict:
    """Read the active menus and the available dishes of the configured business from remy_api.

    Always writes both `menu` and `menu_error`, so a menu from an earlier turn of the thread is never reused.
    remy_api already leaves out dishes of an inactive menu (rule R-1); nothing is filtered here.
    """
    business_id = load_settings().business_id
    get_all = helpers["remy_api_get_all"]
    try:
        menus = await get_all(
            "/api/v1/menus", MenuFilters(business_id=business_id, is_active=True), MenuRead
        )
        dishes = await get_all(
            "/api/v1/dishes", DishFilters(business_id=business_id, is_available=True), DishRead
        )
    except RemyApiError as exc:
        return {"menu": [], "menu_error": str(exc)}

    return {"menu": _group_by_menu(menus, dishes), "menu_error": ""}


def _group_by_menu(menus: list[MenuRead], dishes: list[DishRead]) -> list[dict]:
    names = {m.id: m.name for m in menus}
    grouped: dict[int, list[dict]] = {}
    for d in dishes:
        grouped.setdefault(d.menu_id, []).append(
            {"id": d.id, "name": d.name, "description": d.description, "price": d.price}
        )

    ordered = [mid for mid in names if mid in grouped] + [mid for mid in grouped if mid not in names]
    return [{"menu": names.get(mid, OTHER_MENU_NAME), "dishes": grouped[mid]} for mid in ordered]
