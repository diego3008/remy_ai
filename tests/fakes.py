import json

import httpx
from langchain_core.messages import AIMessage


class FakeRemyApi:
    """Stands in for remy_api: serves /api/v1/menus and /api/v1/dishes from lists, records every request."""

    def __init__(self):
        self.menus: list[dict] = []
        self.dishes: list[dict] = []
        self.customers: list[dict] = []
        self.businesses: set[int] = {1, 7}
        self.requests: list[httpx.Request] = []
        self.status = 200
        self.timeout = False
        self.body = None  # raw body override (for malformed JSON)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.timeout:
            raise httpx.ReadTimeout("slow", request=request)
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "boom"})
        if self.body is not None:
            return httpx.Response(200, content=self.body)
        if request.url.path == "/api/v1/customers":
            return self._customers(request)
        rows = {"/api/v1/menus": self.menus, "/api/v1/dishes": self.dishes}[request.url.path]
        params = request.url.params
        limit = int(params.get("limit", 50))
        offset = int(params.get("offset", 0))
        return httpx.Response(200, json=rows[offset : offset + limit])

    def _customers(self, request: httpx.Request) -> httpx.Response:
        """Like remy_api: GET filters by business_id and phone; POST needs business_id and phone,
        answers 404 for an unknown business and 409 for a duplicate (business_id, phone)."""
        if request.method == "GET":
            params = request.url.params
            rows = [
                c
                for c in self.customers
                if ("business_id" not in params or c["business_id"] == int(params["business_id"]))
                and ("phone" not in params or c["phone"] == params["phone"])
            ]
            limit = int(params.get("limit", 50))
            offset = int(params.get("offset", 0))
            return httpx.Response(200, json=rows[offset : offset + limit])

        body = json.loads(request.content)
        phone = body.get("phone")
        if not isinstance(phone, str) or not 1 <= len(phone) <= 20:
            return httpx.Response(
                422, json={"detail": [{"loc": ["body", "phone"], "msg": "Field required", "type": "missing"}]}
            )
        if body.get("business_id") not in self.businesses:
            return httpx.Response(404, json={"detail": f"Businesses {body.get('business_id')} not found"})
        if any(c["business_id"] == body["business_id"] and c["phone"] == phone for c in self.customers):
            return httpx.Response(
                409, json={"detail": "Constraint violation: duplicate key uq_customer_business_phone"}
            )
        row = {
            "id": len(self.customers) + 1,
            "business_id": body["business_id"],
            "phone": phone,
            "name": body.get("name"),
            "default_address": body.get("default_address"),
            "created_at": "2026-11-30T10:00:00",
            "updated_at": "2026-11-30T10:00:00",
        }
        self.customers.append(row)
        return httpx.Response(201, json=row)

    @property
    def urls(self) -> list[str]:
        return [str(r.url.raw_path, "ascii") for r in self.requests]


def make_recording_llm(answer: str = "respuesta del modelo"):
    """A fake ChatOpenAI class that records every prompt it receives."""

    class RecordingLLM:
        prompts: list[str] = []

        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, prompt_value, *args, **kwargs):
            RecordingLLM.prompts.append(prompt_value.to_string())
            return AIMessage(content=answer)

    return RecordingLLM


def dish(id, menu_id, name, price="55.50", description=None, is_available=True):
    return {
        "id": id,
        "menu_id": menu_id,
        "name": name,
        "description": description,
        "price": price,
        "is_available": is_available,
        "created_at": "2026-11-01T10:00:00",
        "updated_at": "2026-11-01T10:00:00",
    }


def menu(id, name, is_active=True, business_id=7):
    return {
        "id": id,
        "business_id": business_id,
        "name": name,
        "is_active": is_active,
        "created_at": "2026-11-01T10:00:00",
        "updated_at": "2026-11-01T10:00:00",
    }


def customer(id, phone, name="Ana", business_id=7, default_address=None):
    return {
        "id": id,
        "business_id": business_id,
        "phone": phone,
        "name": name,
        "default_address": default_address,
        "created_at": "2026-11-01T10:00:00",
        "updated_at": "2026-11-01T10:00:00",
    }
