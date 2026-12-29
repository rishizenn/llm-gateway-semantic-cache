"""The main flow: rate limit -> exact cache -> semantic cache -> provider -> save -> log.

Identical requests that arrive together go through it once and share the answer.
"""
import asyncio
import logging
import math
import random
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from decimal import Decimal
from functools import partial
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
from ..llm.router import complete, plan_routes, stream
from ..schemas import Attempt, CompletionRequest
from .analytics_service import write_log
from .single_flight import SingleFlight
from .streaming import DONE, LiveAnswer, event, last_event, replay, text_event


log = logging.getLogger("uvicorn.error")
ANSWER_FIELDS = ("provider", "upstream_model", "choices")
NO_TOKENS = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
ERROR_STATUS = {
    "provider_timeout": 504,
    "provider_rate_limited": 503,
    "provider_unavailable": 503,
    "provider_rejected_request": 422,
    "provider_configuration_error": 502,
    "provider_invalid_response": 502,
    "content_blocked": 422,
    "answer_too_similar": 502,
    "circuit_open": 503,
}
# Only these count towards the circuit breaker. A used-up quota or a bad request does not mean "down".
PROVIDER_IS_DOWN = {"provider_timeout", "provider_unavailable", "provider_invalid_response"}
RETRY_WAIT = (0.1, 0.5)  # Seconds. Random, so failed requests don't all retry together.
MIN_RETRY_TIME = 1  # Seconds. With less than this left, a retry would only time out.


@dataclass
class Reply:
    """events is set when the answer should be streamed. close must then be called at the end."""
    status_code: int
    body: dict
    headers: dict
    events: AsyncIterator[str] | None = None
    close: Callable | None = None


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
    logged: bool = False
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
        self.flights = SingleFlight()

    async def handle(self, body: CompletionRequest, model: Model, owner: str | None) -> Reply:
        reply = await self.answer(Trace(body, owner), model)
        if body.stream and reply.status_code == 200 and reply.events is None:
            reply.events = replay(reply.body)
        return reply

    async def answer(self, trace: Trace, model: Model) -> Reply:
        body, owner = trace.body, trace.owner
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
        try:
            if trace.caching and not body.stream:
                # exact_key includes the client, so different clients never share an answer.
                key = (exact_key(owner, self.settings.mode, model, body), body.cache_mode, body.allow_fallback)
                (served, result), shared = await self.flights.run(key, partial(self.resolve, trace, model))
            else:
                (served, result), shared = await self.resolve(trace, model), False
        except ProviderError as error:
            if error.retry_after:
                trace.headers["Retry-After"] = str(error.retry_after)
            return await self.finish(trace, error.code, ERROR_STATUS[error.code])
        if isinstance(result, LiveAnswer):
            return Reply(200, {}, trace.headers, self.relay(trace, served, result),
                         partial(self.hang_up, trace, result))
        if shared and isinstance(result, Result):
            result = Hit(self.entry(served, result), "shared")
        if isinstance(result, Hit):
            return await self.finish_hit(trace, served, result)
        return await self.finish_fresh(trace, served, result)

    async def resolve(self, trace: Trace, model: Model) -> tuple[Model, Hit | Result | LiveAnswer]:
        """Find a saved answer, or get a new one and save it."""
        hit = await self.find_saved(trace, model)
        if hit:
            return model, hit
        served, result = await self.ask_providers(trace, model)
        if isinstance(result, Result):
            await self.save(trace, served, result)
        return served, result

    async def relay(self, trace: Trace, served: Model, live: LiveAnswer) -> AsyncIterator[str]:
        """Pass the words on as they arrive. After the first words it is too late to switch provider."""
        try:
            async for text in live.text():
                yield text_event(trace.id, served.alias, text)
        except ProviderError as error:
            reply = await self.finish(trace, error.code, ERROR_STATUS[error.code])
            yield event(reply.body)
            return
        await self.save(trace, served, live.result)
        reply = await self.finish_fresh(trace, served, live.result)
        yield last_event(reply.body)
        yield DONE

    async def hang_up(self, trace: Trace, live: LiveAnswer):
        """Runs after every stream. If the client left early, stop the provider and log it."""
        await live.close()
        if not trace.logged:
            await self.finish(trace, "client_disconnected", 499)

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

    async def ask_providers(self, trace: Trace, model: Model) -> tuple[Model, Result | Hit | LiveAnswer]:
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
            failure.retry_after = max(1, math.ceil(wait))
        raise failure

    async def ask_provider(self, trace: Trace, route: Model, primary: bool,
                           deadline: float) -> Result | LiveAnswer:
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
            record = partial(self.record, trace, route, ticket, started)
            call = self.client, self.settings, route, trace.body, primary, limit - started
            status, live = "cancelled", None
            try:
                if trace.body.stream:
                    pieces = stream(*call)
                    live = LiveAnswer(await anext(pieces), pieces, record)
                    return live
                result = await complete(*call)
                status = "success"
                return result
            except ProviderError as error:
                status = error.code
                failure = error
            finally:
                # Also runs if the request is cancelled. A live answer records its own result when it ends.
                if live is None:
                    record(status)
            # A timeout is not retried: the client has already waited long enough.
            wait = random.uniform(*RETRY_WAIT)
            time_left = limit - time.perf_counter() - wait
            if retried or status != "provider_unavailable" or breaker.state != "closed" or time_left < MIN_RETRY_TIME:
                raise failure
            await asyncio.sleep(wait)
            retried = True

    def record(self, trace: Trace, route: Model, ticket: int, started: float, status: str):
        """Tell the circuit breaker how one try went, and add it to the response."""
        worked = True if status == "success" else False if status in PROVIDER_IS_DOWN else None
        self.breakers[route.provider].finish(ticket, worked)
        trace.attempts.append(Attempt(
            model=route.alias, status=status, latency_ms=round((time.perf_counter() - started) * 1000)))

    def entry(self, model: Model, result: Result) -> dict:
        """An answer in the form that is saved, always naming the model that wrote it."""
        cost = estimate(model, result.usage)
        return {
            "provider": model.provider, "upstream_model": model.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text},
                         "finish_reason": result.finish_reason}],
            "original_tokens": result.usage.total_tokens if result.usage else None,
            "original_cost_usd": str(cost) if cost is not None else None,
        }

    async def save(self, trace: Trace, model: Model, result: Result):
        if not trace.caching or result.finish_reason != "stop" or not result.text.strip():
            return  # Only complete answers are worth reusing.
        body, mode, ttl, entry = trace.body, self.settings.mode, self.settings.cache_ttl, self.entry(model, result)
        await self.exact.put(exact_key(trace.owner, mode, model, body), entry, ttl)
        if trace.embedding:
            await run_in_threadpool(self.semantic.save, trace.owner, config_hash(mode, model, body),
                                    single_question(body), trace.embedding, entry, ttl)

    async def finish_fresh(self, trace: Trace, model: Model, result: Result) -> Reply:
        entry = self.entry(model, result)
        return await self.finish(
            trace, "success", 200, {name: entry[name] for name in ANSWER_FIELDS}, model,
            usage=result.usage.model_dump() if result.usage else None, cost=estimate(model, result.usage))

    async def finish_hit(self, trace: Trace, model: Model, hit: Hit) -> Reply:
        answer = {name: hit.answer[name] for name in ANSWER_FIELDS}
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
        trace.logged = True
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
