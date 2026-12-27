"""The three database tables."""
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, Numeric, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from ..config import EMBEDDING_SIZE


def utc_now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class APIKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(60))
    prefix: Mapped[str] = mapped_column(String(16))
    digest: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class CachedResponse(Base):
    """One saved answer, plus the embedding of the question it answered."""
    __tablename__ = "cached_responses"
    __table_args__ = (Index("ix_cached_responses_scope", "client_id", "config_hash", "expires_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    client_id: Mapped[str] = mapped_column(ForeignKey("api_keys.id"))
    prompt: Mapped[str] = mapped_column(Text)
    # A real vector column on PostgreSQL; a plain JSON list on SQLite.
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_SIZE).with_variant(JSON(), "sqlite"))
    response: Mapped[dict] = mapped_column(JSON)
    provider: Mapped[str] = mapped_column(String(40))
    model: Mapped[str] = mapped_column(String(100))
    config_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class RequestLog(Base):
    """One row per chat request. Never contains the prompt or the answer."""
    __tablename__ = "request_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, default=utc_now)
    mode: Mapped[str] = mapped_column(String(8), index=True)
    requested_model: Mapped[str] = mapped_column(String(100))
    served_model: Mapped[str | None] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(40))
    latency_ms: Mapped[int] = mapped_column(Integer)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    total_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(20, 12))
    fallback: Mapped[bool]
    cache_mode: Mapped[str] = mapped_column(String(8))
    cache_type: Mapped[str | None] = mapped_column(String(8))
    similarity_score: Mapped[float | None] = mapped_column(Float)
    tokens_saved: Mapped[int | None] = mapped_column(Integer)
    cost_saved_usd: Mapped[Decimal | None] = mapped_column(Numeric(20, 12))
