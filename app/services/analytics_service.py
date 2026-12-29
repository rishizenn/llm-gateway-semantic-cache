"""Writes request logs and turns them into reports."""
import math
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database.models import APIKey, RequestLog


SUCCESS = RequestLog.status == "success"
EXACT = RequestLog.cache_type == "exact"
SEMANTIC = RequestLog.cache_type == "semantic"
SHARED = RequestLog.cache_type == "shared"  # Waited for an identical request that was already running.


def timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def key_details(key: APIKey) -> dict:
    return {
        "id": key.id, "name": key.name, "prefix": key.prefix,
        "created_at": timestamp(key.created_at), "revoked_at": timestamp(key.revoked_at),
    }


def write_log(engine, fields: dict):
    with Session(engine) as session:
        session.add(RequestLog(**fields))
        session.commit()


def scope(owner: str | None, mode: str, since: datetime) -> list:
    return [RequestLog.key_id == owner, RequestLog.mode == mode, RequestLog.created_at >= since]


def cache_stats(engine, filters: list) -> dict:
    """Hit ratio counts only requests that asked for caching and succeeded."""
    eligible = SUCCESS & (RequestLog.cache_mode != "off")
    with Session(engine) as session:
        total, exact, semantic, shared, tokens, cost = session.execute(
            select(
                func.count().filter(eligible), func.count().filter(EXACT), func.count().filter(SEMANTIC),
                func.count().filter(SHARED), func.sum(RequestLog.tokens_saved), func.sum(RequestLog.cost_saved_usd),
            ).select_from(RequestLog).where(*filters)
        ).one()
    hits = exact + semantic + shared
    return {
        "eligible_requests": total,
        "exact_hits": exact,
        "semantic_hits": semantic,
        "shared_hits": shared,
        "misses": total - hits,
        "hit_ratio_percent": round(100 * hits / total, 1) if total else None,
        "tokens_saved": tokens or 0,
        "estimated_cost_saved_usd": str(cost) if cost is not None else None,
    }


def p95_latency(session: Session, filters: list, count: int) -> int | None:
    """Sort by latency and take the value that 95% of requests are at or below."""
    if not count:
        return None
    return session.scalar(
        select(RequestLog.latency_ms).where(*filters)
        .order_by(RequestLog.latency_ms).offset(math.ceil(0.95 * count) - 1).limit(1)
    )


def report(engine, filters: list, limit: int) -> dict:
    provider_call = SUCCESS & RequestLog.cache_type.is_(None)
    with Session(engine) as session:
        count, succeeded, average, fallbacks, tokens, cost, priced, served = session.execute(
            select(
                func.count(), func.count().filter(SUCCESS),
                func.avg(RequestLog.latency_ms).filter(SUCCESS),
                func.count().filter(RequestLog.fallback.is_(True)),
                func.sum(RequestLog.total_tokens).filter(provider_call),
                func.sum(RequestLog.cost_usd).filter(provider_call),
                func.count(RequestLog.cost_usd).filter(provider_call),
                func.count().filter(provider_call),
            ).select_from(RequestLog).where(*filters)
        ).one()
        p95 = p95_latency(session, [*filters, SUCCESS], succeeded)
        breakdown = session.execute(
            select(RequestLog.served_model, func.count()).where(*filters, SUCCESS)
            .group_by(RequestLog.served_model).order_by(RequestLog.served_model)
        ).all()
        rows = session.scalars(
            select(RequestLog).where(*filters).order_by(RequestLog.created_at.desc(), RequestLog.id).limit(limit)
        ).all()
    return {
        "requests": count,
        "successful": succeeded,
        "fallbacks": fallbacks,
        "average_latency_ms": round(float(average)) if average is not None else None,
        "p95_latency_ms": p95,
        "provider_tokens": tokens or 0,
        "estimated_cost_usd": str(cost) if cost is not None else None,
        "unpriced_requests": served - priced,
        "cache": cache_stats(engine, filters),
        "models": [{"model": model, "requests": requests} for model, requests in breakdown],
        "recent": [
            {
                "id": row.id, "created_at": timestamp(row.created_at),
                "requested_model": row.requested_model, "served_model": row.served_model,
                "status": row.status, "latency_ms": row.latency_ms,
                "prompt_tokens": row.prompt_tokens, "completion_tokens": row.completion_tokens,
                "total_tokens": row.total_tokens,
                "cost_usd": str(row.cost_usd) if row.cost_usd is not None else None,
                "fallback": row.fallback, "cache_type": row.cache_type,
                "similarity_score": row.similarity_score,
            }
            for row in rows
        ],
    }
