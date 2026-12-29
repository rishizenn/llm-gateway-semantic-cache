"""Builds the app: connects the parts at startup and registers the routes."""
import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

from .api import cache, chat, keys, system, usage
from .cache.redis_cache import ExactCache, RedisLink
from .cache.semantic_cache import SemanticCache
from .config import Settings, load_settings
from .database.connection import database, prepare
from .embeddings.embedder import Embedder
from .gateway.rate_limiter import RateLimiter
from .services.chat_service import ChatService


class ResponseHeaders:
    """Plain ASGI, because FastAPI's @middleware wraps streams and complicates client disconnects."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                if scope["path"].startswith("/v1/") or scope["path"] == "/dashboard/config":
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_headers if scope["type"] == "http" else send)


def create_app(settings: Settings | None = None, embedder=None) -> FastAPI:
    """Tests pass their own settings and a fake embedder."""
    settings = settings or load_settings()
    engine = database(settings.database_url)

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        redis = RedisLink(settings.redis_url)
        loading = None
        try:
            vectors = await run_in_threadpool(prepare, engine)
            if redis.configured:
                await redis.ping()
            semantic = None
            if settings.semantic_enabled and vectors:
                model = embedder or Embedder(settings.embedding_cache_dir)
                semantic = SemanticCache(engine, model, settings.similarity_threshold)
                if embedder is None:
                    # Load in the background so the app can answer straight away.
                    loading = asyncio.create_task(run_in_threadpool(model.load))
            exact = ExactCache(redis)
            async with httpx.AsyncClient(timeout=settings.timeout, trust_env=False) as client:
                api.state.redis, api.state.exact, api.state.semantic = redis, exact, semantic
                api.state.chat = ChatService(settings, engine, client, RateLimiter(redis), exact, semantic)
                yield
        finally:
            if loading:
                await loading
            await redis.close()
            await run_in_threadpool(engine.dispose)

    api = FastAPI(title="LLM Gateway with Semantic Caching", version="2.0.0", lifespan=lifespan)
    api.state.settings, api.state.engine = settings, engine
    api.mount("/assets", StaticFiles(directory=system.ASSETS), name="assets")
    for module in (system, chat, cache, usage, keys):
        api.include_router(module.router)

    api.add_middleware(ResponseHeaders)

    @api.exception_handler(RequestValidationError)
    async def validation_error(_, exc):
        details = [{"field": ".".join(map(str, item["loc"])), "message": item["msg"]} for item in exc.errors()]
        return JSONResponse({"error": "invalid_request", "issues": details}, status_code=422)

    @api.exception_handler(SQLAlchemyError)
    @api.exception_handler(RedisError)
    async def storage_error(_, __):
        return JSONResponse({"error": "storage_unavailable"}, status_code=503)

    return api


app = create_app()
