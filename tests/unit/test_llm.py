import httpx
import pytest

from campus_copilot.domain.models import Unavailable
from campus_copilot.infrastructure.llm import OllamaModel


async def test_ollama_timeout_is_reported_as_unavailable() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] == 0.1
        raise httpx.ReadTimeout("Isolated provider timeout", request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(respond)
    ) as client:
        model = OllamaModel(client, "local-model", timeout=0.1)
        with pytest.raises(Unavailable, match="Local language model request failed"):
            await model.generate("System prompt", "Test question", {})
