import asyncio
import logging
from typing import Any

import httpx
from pydantic import SecretStr

from campus_copilot.domain.models import ModelReply, Unavailable, Usage

logger = logging.getLogger(__name__)


class OllamaModel:
    def __init__(self, client: httpx.AsyncClient, model: str, timeout: float):
        self.client = client
        self.model = model
        self.timeout = timeout

    async def ready(self) -> bool:
        try:
            response = await self.client.get("/api/tags", timeout=3)
            response.raise_for_status()
            return any(row.get("name") == self.model for row in response.json()["models"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False

    async def generate(self, system: str, user: str, schema: dict) -> ModelReply:
        payload = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0, "num_predict": 650, "num_ctx": 6144},
        }
        try:
            for attempt in range(2):
                response = await self.client.post("/api/chat", json=payload, timeout=self.timeout)
                if response.status_code != 503 or attempt:
                    break
                logger.warning(
                    "llm_retry", extra={"provider": "ollama", "model": self.model, "retry": 1}
                )
                await asyncio.sleep(0.35)
            response.raise_for_status()
            result = response.json()
            return ModelReply(
                result["message"]["content"],
                Usage(
                    input_tokens=result.get("prompt_eval_count"),
                    output_tokens=result.get("eval_count"),
                ),
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise Unavailable("Local language model request failed") from exc


class OpenAIModel:
    def __init__(self, key: SecretStr, model: str, timeout: float):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(
            api_key=key.get_secret_value(),
            timeout=timeout,
            max_retries=1,
            base_url="https://api.openai.com/v1",
        )
        self.model = model

    async def ready(self) -> bool:
        from openai import OpenAIError

        try:
            await self.client.models.retrieve(self.model, timeout=3)
            return True
        except OpenAIError:
            return False

    async def generate(self, system: str, user: str, schema: dict) -> ModelReply:
        from openai import OpenAIError

        output_format: Any = {
            "type": "json_schema",
            "json_schema": {"name": "campus_response", "strict": False, "schema": schema},
        }
        try:
            result = await self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                max_completion_tokens=650,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format=output_format,
            )
            message = result.choices[0].message.content
            if not message:
                raise Unavailable("Configured provider did not return a structured response")
            usage = result.usage
            return ModelReply(
                message,
                Usage(
                    input_tokens=usage.prompt_tokens if usage else None,
                    output_tokens=usage.completion_tokens if usage else None,
                ),
            )
        except OpenAIError as exc:
            raise Unavailable("Configured language model provider request failed") from exc

    async def close(self) -> None:
        await self.client.close()
