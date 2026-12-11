import hashlib
import logging

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from campus_copilot.domain.models import Answer, RateLimited, Unavailable

LOGGER = logging.getLogger(__name__)
RATE_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return count
"""


class RedisStore:
    def __init__(self, url: str, prefix: str):
        self.client = Redis.from_url(
            url,
            socket_connect_timeout=3,
            socket_timeout=3,
            decode_responses=True,
        )
        self.prefix = prefix

    async def limit(self, scope: str, key: str, quota: int, seconds: int) -> None:
        identity = hashlib.sha256(key.encode()).hexdigest()
        try:
            count = await self.client.execute_command(
                "EVAL", RATE_SCRIPT, 1, f"{self.prefix}:limit:{scope}:{identity}", seconds
            )
        except RedisError as exc:
            raise Unavailable("Rate limiting is temporarily unavailable") from exc
        if count > quota:
            raise RateLimited("Too many requests. Please try again later.")

    async def get(self, key: str) -> Answer | None:
        try:
            value = await self.client.get(f"{self.prefix}:{key}")
            return Answer.model_validate_json(value) if value else None
        except (RedisError, ValidationError):
            LOGGER.warning("cache_read_failed", extra={"stage": "cache"})
            return None

    async def set(self, key: str, answer: Answer, ttl: int) -> None:
        try:
            await self.client.set(f"{self.prefix}:{key}", answer.model_dump_json(), ex=ttl)
        except RedisError:
            LOGGER.warning("cache_write_failed", extra={"stage": "cache"})

    async def ready(self) -> bool:
        return bool(await self.client.execute_command("PING"))

    async def close(self) -> None:
        await self.client.aclose()
