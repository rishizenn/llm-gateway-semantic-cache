"""Limits how many requests each client may send per minute."""
import asyncio
import time

from redis.exceptions import RedisError

from ..cache.redis_cache import RedisLink


# Redis runs this as one uninterruptible step, so two requests can't both take the last slot.
RATE_SCRIPT = """
local now = redis.call('TIME')
local remaining = tonumber(ARGV[2]) - tonumber(now[1]) % tonumber(ARGV[2])
local count = tonumber(redis.call('GET', KEYS[1]) or '0')
if count >= tonumber(ARGV[1]) then
    return {count, remaining, 0}
end
count = redis.call('INCR', KEYS[1])
if count == 1 then redis.call('EXPIREAT', KEYS[1], tonumber(now[1]) + remaining) end
return {count, remaining, 1}
"""


class RateLimiter:
    def __init__(self, link: RedisLink):
        self.link = link
        self.lock = asyncio.Lock()
        self.window = -1
        self.counters: dict[str, int] = {}

    async def consume(self, key: str, limit: int) -> tuple[bool, int, int]:
        """Returns (allowed, requests left, seconds until reset)."""
        if self.link.usable:
            try:
                count, reset, allowed = await self.link.client.eval(RATE_SCRIPT, 1, f"llmg:rate:{key}", limit, 60)
                return bool(allowed), limit - count, reset
            except RedisError:
                self.link.failed()  # Fall through: keep limiting from memory.
        async with self.lock:
            window, elapsed = divmod(int(time.time()), 60)
            if self.window != window:
                self.window = window
                self.counters.clear()
            count = self.counters.get(key, 0)
            allowed = count < limit
            if allowed:
                count += 1
                self.counters[key] = count
            return allowed, limit - count, 60 - elapsed
