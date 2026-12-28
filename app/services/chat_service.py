"""The main flow: rate limit -> exact cache -> semantic cache -> provider -> save -> log."""
import asyncio
import logging
import math
import random
import time
from dataclasses import dataclass, field
from decimal import Decimal
from uuid import uuid4

import httpx
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from ..cache.keys import config_hash, exact_key
from ..cache.redis_cache import ExactCache
from ..cache.semantic_cache import Lookup, SemanticCache
from ..config import Model, Settings
from ..gateway.rate_limiter import RateLimiter
from ..llm.base import ProviderError, Result, estimate
from ..llm.breaker import CircuitBreaker
from ..llm.router import complete, plan_routes
from ..schemas import Attempt, CompletionRequest
from .analytics_service import write_log


log = logging.getLogger("uvicorn.error")
NO_TOKENS = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
ERROR_STATUS = {
    "provider_timeout": 504,
    "provider_rate_limited": 503,
    "provider_unavailable": 503,
    "provider_rejected_request": 422,
    "provider_configuration_error": 502,
    "provider_invalid_response": 502,
    "content_blocked": 422,
    "circuit_open": 503,
}
# Only these count towards the circuit breaker. A used-up quota or a bad request does not mean "down".
PROVIDER_IS_DOWN = {"provider_timeout", "provider_unavailable", "provider_invalid_response"}
RETRY_WAIT = (0.1, 0.5)  # Seconds. Random, so failed requests don't all retry together.
MIN_RETRY_TIME = 1  # Seconds. With less than this left, a retry would only time out.


@dataclass
class Reply:
    status_code: int
    body: dict
    headers: dict


@dataclass
class Trace:
    """What we learn about one request while handling it."""
    body: CompletionRequest
    owner: str | None
    id: str = field(default_factory=lambda: str(uuid4()))
    started: float = field(default_factory=time.perf_counter)
    headers: dict = field(default_factory=dict)
    attempts: list[Attempt] = field(default_factory=list)


def single_question(body: CompletionRequest) -> str | None:
    """The question, if this is not a back-and-forth conversation."""
    turns = [message for message in body.messages if message.role != "system"]
    return turns[0].content if len(turns) == 1 else None


class ChatService:
    def __init__(self, settings: Settings, engine, client: httpx.AsyncClient, limiter: RateLimiter,
                 exact: ExactCache, semantic: SemanticCache | None):
        self.settings = settings
        self.engine = engine
        self.client = client
        self.limiter = limiter
        self.exact = exact
        self.semantic = semantic
        self.breakers = {
            model.provider: CircuitBreaker(settings.breaker_failures, settings.breaker_skip_seconds)
            for model in settings.models.values()
        }

    async def handle(self, body: CompletionRequest, model: Model, owner: str | None) -> Reply:
        trace = Trace(body, owner)
        allowed, remaining, reset = await self.limiter.consume(owner or "public-demo", self.settings.rate_limit)
        trace.headers = {
            "X-Request-ID": trace.id,
            "X-RateLimit-Limit": str(self.settings.rate_limit),
            "X-RateLimit-Remaining": str(max(remaining, 0)),
            "X-RateLimit-Reset": str(reset),
        }
        if not allowed:
            trace.headers["Retry-After"] = str(reset)
            return await self.finish(trace, "gateway_rate_limited", 429)

        # The demo key is shared by everyone, so it never uses a cache.
        caching = body.cache_mode != "off" and self.settings.cache_ttl > 0 and owner is not None
        question = lookup = key = config = None
        if caching:
            # 1. Exact cache
            key = exact_key(owner, self.settings.mode, model, body)
            saved = await self.exact.get(key)
            if saved is not None:
                return await self.finish_hit(trace, model, saved, "exact")

            # 2. Semantic cache
            question = single_question(body)
            if body.cache_mode == "semantic" and question and self.semantic and self.semantic.accepts(question):
                config = config_hash(self.settings.mode, model, body)
                lookup = await run_in_threadpool(self.semantic.lookup, owner, config, question)
                if lookup.match:
                    # Not copied to the exact cache: reuse must end when the original answer expires.
                    return await self.finish_hit(trace, model, lookup.match.response, "semantic", lookup.match.score)

        # 3. Provider
        try:
            served, result = await self.ask_providers(trace, model)
        except ProviderError as error:
            return await self.finish(trace, error.code, ERROR_STATUS[error.code])
        cost = estimate(served, result.usage)
        answer = {
            "provider": served.provider, "upstream_model": served.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text},
                         "finish_reason": result.finish_reason}],
        }

        # 4. Save, but only complete answers from the model that was asked for
        if caching and served == model and result.finish_reason == "stop" and result.text.strip():
            await self.save(owner, key, config, question, lookup, {
                **answer,
                "original_tokens": result.usage.total_tokens if result.usage else None,
                "original_cost_usd": str(cost) if cost is not None else None,
            })
        return await self.finish(
            trace, "success", 200, answer, served,
            usage=result.usage.model_dump() if result.usage else None, cost=cost)

    async def ask_providers(self, trace: Trace, model: Model) -> tuple[Model, Result]:
        """Try the selected model, then the fallback models."""
        deadline = time.perf_counter() + self.settings.deadline
        routes = plan_routes(self.settings, model, trace.body.allow_fallback)
        failure = None
        for route in routes:
            try:
                return route, await self.ask_provider(trace, route, route == model, deadline)
            except ProviderError as error:
                # A real failure tells the client more than "skipped" does.
                if failure is None or error.code != "circuit_open":
                    failure = error
                if not error.retryable or time.perf_counter() >= deadline:
                    break
        if failure.code == "circuit_open":
            wait = min(self.breakers[route.provider].seconds_left for route in routes)
            trace.headers["Retry-After"] = str(max(1, math.ceil(wait)))
        raise failure

    async def ask_provider(self, trace: Trace, route: Model, primary: bool, deadline: float) -> Result:
        """Call one provider, with one retry after a brief error. Both tries share one time limit."""
        breaker = self.breakers[route.provider]
        limit = min(deadline, time.perf_counter() + self.settings.timeout)
        retried = False
        while True:
            started = time.perf_counter()
            ticket = breaker.start()
            if ticket is None:
                trace.attempts.append(Attempt(model=route.alias, status="circuit_open", latency_ms=0))
                raise ProviderError("circuit_open", retryable=True)
            status, worked = "success", None
            try:
                result = await complete(
                    self.client, self.settings, route, trace.body, primary, limit - started)
                worked = True
                return result
            except ProviderError as error:
                status = error.code
                worked = False if status in PROVIDER_IS_DOWN else None
                failure = error
            finally:
                # Also runs if the request is cancelled, so a test request never blocks the next one.
                breaker.finish(ticket, worked)
                trace.attempts.append(Attempt(
                    model=route.alias, status=status, latency_ms=round((time.perf_counter() - started) * 1000)))
            # A timeout is not retried: the client has already waited long enough.
            wait = random.uniform(*RETRY_WAIT)
            time_left = limit - time.perf_counter() - wait
            if retried or status != "provider_unavailable" or breaker.state != "closed" or time_left < MIN_RETRY_TIME:
                raise failure
            await asyncio.sleep(wait)
            retried = True

    async def save(self, owner: str, key: str, config: str | None, question: str | None,
                   lookup: Lookup | None, entry: dict):
        ttl = self.settings.cache_ttl
        await self.exact.put(key, entry, ttl)
        if lookup and lookup.embedding:
            await run_in_threadpool(self.semantic.save, owner, config, question, lookup.embedding, entry, ttl)

    async def finish_hit(self, trace: Trace, model: Model, saved: dict, cache_type: str, score=None) -> Reply:
        answer = {name: saved[name] for name in ("provider", "upstream_model", "choices")}
        cost = saved.get("original_cost_usd")
        return await self.finish(
            trace, "success", 200, answer, model, usage=NO_TOKENS, cost=Decimal(0), cache_type=cache_type,
            score=score, tokens_saved=saved.get("original_tokens"),
            cost_saved=Decimal(cost) if cost is not None else None)

    async def finish(self, trace: Trace, status: str, status_code: int, answer: dict | None = None,
                     served: Model | None = None, usage: dict | None = None, cost: Decimal | None = None,
                     cache_type: str | None = None, score: float | None = None,
                     tokens_saved: int | None = None, cost_saved: Decimal | None = None) -> Reply:
        """Every request ends here: write one log row and build the response."""
        requested = trace.body.model
        fallback = served is not None and served.alias != requested
        latency = round((time.perf_counter() - trace.started) * 1000)
        shared = {"id": trace.id, "mode": self.settings.mode, "requested_model": requested,
                  "latency_ms": latency, "fallback": fallback, "cache_type": cache_type,
                  "similarity_score": score}
        try:
            await run_in_threadpool(write_log, self.engine, {
                **shared, **(usage or {}), "key_id": trace.owner, "status": status,
                "served_model": served.alias if served else None, "cost_usd": cost,
                "cache_mode": trace.body.cache_mode, "tokens_saved": tokens_saved, "cost_saved_usd": cost_saved,
            })
        except SQLAlchemyError:
            log.error("Could not write the log row for request %s.", trace.id, exc_info=True)
        body = {
            **shared, "model": served.alias if served else None, "cache_hit": cache_type is not None,
            "attempts": [attempt.model_dump() for attempt in trace.attempts],
        }
        if answer is None:
            body["error"] = status
        else:
            body.update(answer, usage=usage, estimated_cost_usd=str(cost) if cost is not None else None)
        return Reply(status_code, body, trace.headers)
