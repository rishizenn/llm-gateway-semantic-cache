from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ..config import DEMO_KEY
from ..database.connection import ping


ASSETS = Path(__file__).parents[1] / "static"
router = APIRouter()


@router.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ASSETS / "index.html", headers={
        "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    })


@router.get("/dashboard/config", include_in_schema=False)
def dashboard_config(request: Request):
    settings = request.app.state.settings
    return {"mode": settings.mode, "demo_key": DEMO_KEY if settings.demo else None,
            "key_management": bool(settings.admin_token)}


@router.get("/health", tags=["health"])
async def health(request: Request):
    """503 if the database is down. "degraded" means it still answers, but without a cache."""
    state = request.app.state
    await run_in_threadpool(ping, state.engine)
    redis = "not configured"
    if state.redis.configured:
        redis = "ok" if await state.redis.ping() else "unavailable"
    semantic = state.semantic.embedder.status if state.semantic else "off"
    degraded = "unavailable" in (redis, semantic)
    return {"status": "degraded" if degraded else "ok", "mode": state.settings.mode,
            "redis": redis, "semantic_cache": semantic,
            "providers": {name: breaker.status for name, breaker in state.chat.breakers.items()}}
