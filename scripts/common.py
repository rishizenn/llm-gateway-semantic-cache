from app.config import load_settings
from app.embeddings.embedder import Embedder


def load_embedder() -> Embedder:
    print("Loading the embedding model (the first run downloads about 90 MB)...")
    embedder = Embedder(load_settings().embedding_cache_dir)
    embedder.load()
    if embedder.status != "ready":
        raise SystemExit("The embedding model could not be loaded. Check your internet connection.")
    return embedder
