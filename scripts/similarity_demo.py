"""See embeddings for yourself.  Run: .venv\\Scripts\\python.exe -m scripts.similarity_demo

Add your own two sentences:       ... -m scripts.similarity_demo "first" "second"
"""
import math
import sys

from app.cache.safety import same_details
from scripts.common import load_embedder


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """(A . B) / (|A| x |B|): 1 means the same direction, 0 means unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)


PAIRS = [
    ("What is database indexing?", "Explain indexing in a database"),
    ("What is database indexing?", "How do I bake bread?"),
    ("How do I enable dark mode?", "How do I disable dark mode?"),
    ("What is 15% of 200?", "What is 15% of 300?"),
]

if __name__ == "__main__":
    embedder = load_embedder()
    pairs = [tuple(sys.argv[1:3])] if len(sys.argv) >= 3 else PAIRS
    example = embedder.embed(pairs[0][0])
    print(f"\n{pairs[0][0]!r} becomes {len(example)} numbers: {[round(x, 3) for x in example[:4]]}...\n")
    for first, second in pairs:
        score = cosine_similarity(embedder.embed(first), embedder.embed(second))
        print(f"{score:.3f}  {first}  |  {second}")
        if not same_details(first, second):
            print("       ^ blocked by the safety checks, whatever the score")
