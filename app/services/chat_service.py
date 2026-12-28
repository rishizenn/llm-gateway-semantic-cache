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
from ..cache.semantic_cache import SemanticCache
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
    caching: bool = False
    embedding: list[float] | None = None  # Kept so the question is not embedded again for each model.


@dataclass
class Hit:
    """A saved answer."""
    answer: dict
    cache_type: str
    score: float | None = None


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
        trace.caching = body.cache_mode != "off" and self.settings.cache_ttl > 0 and owner is not None

        # 1. Exact cache, then semantic cache
        hit = await self.find_saved(trace, model)
        if hit:
            return await self.finish_hit(trace, model, hit)

        # 2. Provider, or a fallback model's saved answer
        try:
            served, result = await self.ask_providers(trace, model)
        except ProviderError as error:
            return await self.finish(trace, error.code, ERROR_STATUS[error.code])
        if isinstance(result, Hit):
            return await self.finish_hit(trace, served, result)
        cost = estimate(served, result.usage)
        answer = {
            "provider": served.provider, "upstream_model": served.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text},
                         "finish_reason": result.finish_reason}],
        }

        # 3. Save complete answers, always under the model that wrote them
        if trace.caching and result.finish_reason == "stop" and result.text.strip():
            await self.save(trace, served, {
                **answer,
                "original_tokens": result.usage.total_tokens if result.usage else None,
                "original_cost_usd": str(cost) if cost is not None else None,
            })
        return await self.finish(
            trace, "success", 200, answer, served,
            usage=result.usage.model_dump() if result.usage else None, cost=cost)

    async def find_saved(self, trace: Trace, model: Model) -> Hit | None:
        """Look for an answer this model already gave to the same client."""
        if not trace.caching:
            return None
        body, mode = trace.body, self.settings.mode
        saved = await self.exact.get(exact_key(trace.owner, mode, model, body))
        if saved is not None:
            return Hit(saved, "exact")
        question = single_question(body)
        if body.cache_mode != "semantic" or not question or not self.semantic or not self.semantic.accepts(question):
            return None
        lookup = await run_in_threadpool(
            self.semantic.lookup, trace.owner, config_hash(mode, model, body), question, trace.embedding)
        trace.embedding = lookup.embedding
        # A match is not copied to the exact cache: reuse must end when the original answer expires.
        return Hit(lookup.match.response, "semantic", lookup.match.score) if lookup.match else None

    async def ask_providers(self, trace: Trace, model: Model) -> tuple[Model, Result | Hit]:
        """Try the selected model, then the fallback models, whose saved answers are checked first."""
        deadline = time.perf_counter() + self.settings.deadline
        routes = plan_routes(self.settings, model, trace.body.allow_fallback)
        failure = None
        for route in routes:
            if route != model:  # The selected model's saved answers were already checked.
                hit = await self.find_saved(trace, route)
                if hit:
                    return route, hit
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

    async def save(self, trace: Trace, model: Model, entry: dict):
        body, mode, ttl = trace.body, self.settings.mode, self.settings.cache_ttl
        await self.exact.put(exact_key(trace.owner, mode, model, body), entry, ttl)
        if trace.embedding:
            await run_in_threadpool(self.semantic.save, trace.owner, config_hash(mode, model, body),
                                    single_question(body), trace.embedding, entry, ttl)

    async def finish_hit(self, trace: Trace, model: Model, hit: Hit) -> Reply:
        answer = {name: hit.answer[name] for name in ("provider", "upstream_model", "choices")}
        cost = hit.answer.get("original_cost_usd")
        return await self.finish(
            trace, "success", 200, answer, model, usage=NO_TOKENS, cost=Decimal(0), cache_type=hit.cache_type,
            score=hit.score, tokens_saved=hit.answer.get("original_tokens"),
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
