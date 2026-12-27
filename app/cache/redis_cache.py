"""Exact cache: the same request again returns the saved answer."""
import asyncio
import json
import logging
import time
from collections import OrderedDict

from redis.asyncio import Redis
from redis.exceptions import RedisError


log = logging.getLogger("uvicorn.error")
PAUSE_SECONDS = 10


class RedisLink:
    """A shared Redis connection that is left alone for a few seconds after it fails.

    Without the pause, every request would wait for its own connection timeout.
    """

    def __init__(self, url: str):
        self.client = Redis.from_url(
            url, decode_responses=True, socket_timeout=1, socket_connect_timeout=1) if url else None
        self.paused_until = 0.0

    @property
    def configured(self) -> bool:
        return self.client is not None

    @property
    def usable(self) -> bool:
        return self.configured and time.monotonic() >= self.paused_until

    def failed(self):
        if self.usable:
            log.warning("Redis is not responding; continuing without it for %s seconds.", PAUSE_SECONDS)
        self.paused_until = time.monotonic() + PAUSE_SECONDS

    async def ping(self) -> bool:
        try:
            await self.client.ping()
            return True
        except RedisError:
            self.failed()
            return False

    async def close(self):
        if self.configured:
            await self.client.aclose()


class ExactCache:
    def __init__(self, link: RedisLink):
        self.link = link
        self.lock = asyncio.Lock()
        self.memory: OrderedDict[str, tuple[float, str]] = OrderedDict()

    async def get(self, key: str) -> dict | None:
        if self.link.configured:
            if not self.link.usable:
                return None
            try:
                value = await self.link.client.get(f"llmg:cache:{key}")
            except RedisError:
                self.link.failed()
                return None
            return json.loads(value) if value else None
        async with self.lock:
            item = self.memory.get(key)
            if item is None:
                return None
            if item[0] <= time.monotonic():
                del self.memory[key]
                return None
            self.memory.move_to_end(key)
            return json.loads(item[1])

    async def put(self, key: str, value: dict, ttl: int):
        encoded = json.dumps(value)
        if self.link.configured:
            if self.link.usable:
                try:
                    await self.link.client.set(f"llmg:cache:{key}", encoded, ex=ttl)
                except RedisError:
                    self.link.failed()
            return
        async with self.lock:
            self.memory[key] = (time.monotonic() + ttl, encoded)
            self.memory.move_to_end(key)
            if len(self.memory) > 256:
                self.memory.popitem(last=False)

    async def clear(self, client_id: str) -> int:
        """Unlike get and put, this raises if Redis is down: never claim to have deleted what we didn't."""
        if self.link.configured:
            keys = [key async for key in self.link.client.scan_iter(f"llmg:cache:{client_id}:*", count=500)]
            deleted = 0
            for start in range(0, len(keys), 500):
                deleted += await self.link.client.delete(*keys[start:start + 500])
            return deleted
        async with self.lock:
            keys = [key for key in self.memory if key.startswith(f"{client_id}:")]
            for key in keys:
                del self.memory[key]
            return len(keys)
