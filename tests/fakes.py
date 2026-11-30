import httpx
from langchain_core.messages import AIMessage


class FakeRemyApi:
    """Stands in for remy_api: serves /api/v1/menus and /api/v1/dishes from lists, records every request."""

    def __init__(self):
        self.menus: list[dict] = []
        self.dishes: list[dict] = []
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
        rows = {"/api/v1/menus": self.menus, "/api/v1/dishes": self.dishes}[request.url.path]
        params = request.url.params
        limit = int(params.get("limit", 50))
        offset = int(params.get("offset", 0))
        return httpx.Response(200, json=rows[offset : offset + limit])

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
