"""Semantic cache: a question with the same meaning returns the saved answer."""
import logging
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..database.models import CachedResponse, utc_now
from .safety import MAX_PROMPT_LENGTH, same_details


log = logging.getLogger("uvicorn.error")
CANDIDATES = 5


@dataclass(frozen=True)
class Match:
    response: dict
    score: float


@dataclass(frozen=True)
class Lookup:
    """embedding is kept so that saving the answer later doesn't compute it twice."""
    embedding: list[float] | None = None
    match: Match | None = None


class SemanticCache:
    def __init__(self, engine, embedder, threshold: float):
        self.engine = engine
        self.embedder = embedder
        self.threshold = threshold

    def accepts(self, prompt: str) -> bool:
        return self.embedder.status == "ready" and len(prompt) <= MAX_PROMPT_LENGTH

    def lookup(self, client_id: str, config: str, prompt: str, embedding: list[float] | None = None) -> Lookup:
        """Any failure here is treated as a miss: the provider can still answer."""
        try:
            if embedding is None:
                embedding = self.embedder.embed(prompt)
            for saved_prompt, response, score in self.nearest(client_id, config, embedding):
                if score < self.threshold:
                    break  # Results are sorted, so the rest are worse.
                if same_details(prompt, saved_prompt):
                    return Lookup(embedding, Match(response, round(score, 4)))
        except Exception:
            log.warning("Semantic lookup failed; treating it as a cache miss.", exc_info=True)
        return Lookup(embedding)

    def nearest(self, client_id: str, config: str, embedding: list[float]) -> list[tuple[str, dict, float]]:
        # These filters are what stop one client, or one model, from getting another's answer.
        scope = (
            CachedResponse.client_id == client_id,
            CachedResponse.config_hash == config,
            CachedResponse.expires_at > utc_now(),
        )
        with Session(self.engine) as session:
            if self.engine.dialect.name == "postgresql":
                distance = CachedResponse.embedding.cosine_distance(embedding)
                rows = session.execute(
                    select(CachedResponse.prompt, CachedResponse.response, distance)
                    .where(*scope).order_by(distance).limit(CANDIDATES)
                ).all()
                return [(prompt, response, 1 - float(gap)) for prompt, response, gap in rows]
            # SQLite has no vector search, so compare against every saved row here instead.
            rows = session.execute(
                select(CachedResponse.id, CachedResponse.prompt, CachedResponse.embedding).where(*scope)
            ).all()
            if not rows:
                return []
            saved, target = np.array([row.embedding for row in rows]), np.array(embedding)
            scores = saved @ target / (np.linalg.norm(saved, axis=1) * np.linalg.norm(target))
            best = np.argsort(-scores)[:CANDIDATES]
            return [
                (rows[i].prompt, session.get_one(CachedResponse, rows[i].id).response, float(scores[i]))
                for i in best
            ]

    def save(self, client_id: str, config: str, prompt: str, embedding: list[float], response: dict, ttl: int):
        now = utc_now()
        try:
            with Session(self.engine) as session:
                session.execute(delete(CachedResponse).where(CachedResponse.expires_at <= now))
                session.add(CachedResponse(
                    client_id=client_id, config_hash=config, prompt=prompt, embedding=embedding,
                    response=response, provider=response["provider"], model=response["upstream_model"],
                    created_at=now, expires_at=now + timedelta(seconds=ttl),
                ))
                session.commit()
        except SQLAlchemyError:
            log.warning("Could not save an answer to the semantic cache.", exc_info=True)

    def clear(self, client_id: str) -> int:
        with Session(self.engine) as session:
            count = session.execute(delete(CachedResponse).where(CachedResponse.client_id == client_id)).rowcount
            session.commit()
            return count

    def count(self, client_id: str) -> int:
        with Session(self.engine) as session:
            return session.scalar(select(func.count()).select_from(CachedResponse).where(
                CachedResponse.client_id == client_id, CachedResponse.expires_at > utc_now()))
