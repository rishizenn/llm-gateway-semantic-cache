"""Turns text into a list of 384 numbers using a small model that runs on this computer."""
import logging
import threading

from ..config import EMBEDDING_MODEL


log = logging.getLogger("uvicorn.error")


class Embedder:
    """status is "loading", "ready" or "unavailable"."""

    def __init__(self, cache_dir: str = ""):
        self.cache_dir = cache_dir or None
        self.status = "loading"
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        """Slow (and downloads about 90 MB the first time), so it runs in a background thread."""
        try:
            from fastembed import TextEmbedding
            self.model = TextEmbedding(EMBEDDING_MODEL, cache_dir=self.cache_dir)
            self.embed("warm up")
            self.status = "ready"
        except Exception:
            log.warning("Embedding model failed to load, so semantic caching is off.", exc_info=True)
            self.status = "unavailable"

    def embed(self, text: str) -> list[float]:
        with self.lock:
            return next(iter(self.model.embed([text]))).tolist()
