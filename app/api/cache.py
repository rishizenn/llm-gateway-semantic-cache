from datetime import timedelta

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from ..database.models import utc_now
from ..gateway.authentication import PrivateIdentity
from ..services.analytics_service import cache_stats, scope
from .usage import Hours


router = APIRouter(prefix="/v1/cache", tags=["cache"])


@router.get("/stats")
def stats(request: Request, owner: PrivateIdentity, hours: Hours = 24):
    state = request.app.state
    filters = scope(owner, state.settings.mode, utc_now() - timedelta(hours=hours))
    return {
        **cache_stats(state.engine, filters),
        "semantic_entries": state.semantic.count(owner) if state.semantic else 0,
        "similarity_threshold": state.settings.similarity_threshold,
        "ttl_seconds": state.settings.cache_ttl,
    }


@router.delete("")
async def clear(request: Request, owner: PrivateIdentity):
    """Deletes only the calling client's saved answers."""
    state = request.app.state
    semantic = await run_in_threadpool(state.semantic.clear, owner) if state.semantic else 0
    exact = await state.exact.clear(owner)
    return {"deleted_exact": exact, "deleted_semantic": semantic}
