"""Compares three modes on the same questions: no cache, exact cache, semantic cache.

Mock providers, free:     .venv\\Scripts\\python.exe -m scripts.benchmark
One real free provider:   .venv\\Scripts\\python.exe -m scripts.benchmark --live groq/default
Live mode uses your daily quota, so it asks a shorter list and prints the call count first.
"""
import argparse
import json
import math
import random
import time
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from app.config import Model, load_settings
from app.main import create_app
from scripts.common import load_embedder


QUESTIONS = Path(__file__).parents[1] / "data" / "benchmark_questions.json"
ADMIN = "benchmark-only-admin-token-not-a-secret"


def workload(groups: list[list[str]]) -> list[tuple[int, str]]:
    """Each wording once, plus an exact repeat of each group's first wording, in a fixed random order."""
    items = [(group, text) for group, texts in enumerate(groups) for text in [*texts, texts[0]]]
    random.Random(7).shuffle(items)
    return items


def percentile(values: list[float], share: float) -> float:
    return sorted(values)[math.ceil(share * len(values)) - 1]


def run(settings, embedder, mode: str, model: str, items, pause: float) -> dict:
    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = replace(settings, database_url=f"sqlite:///{folder}/benchmark.db")
        with TestClient(create_app(settings, embedder)) as client:
            key = client.post("/v1/keys", headers={"Authorization": f"Bearer {ADMIN}"}, json={"name": "Benchmark"})
            headers = {"Authorization": f"Bearer {key.json()['api_key']}"}
            latencies, wrong, answered_by = [], 0, {}
            for group, question in items:
                started = time.perf_counter()
                reply = client.post("/v1/chat/completions", headers=headers, json={
                    "model": model, "cache_mode": mode, "allow_fallback": False,
                    # Short answers save quota, and cut-off answers would never be cached.
                    "messages": [{"role": "system", "content": "Answer in two sentences."},
                                 {"role": "user", "content": question}],
                })
                latencies.append((time.perf_counter() - started) * 1000)
                if reply.status_code != 200:
                    raise SystemExit(f"Stopped: {reply.json()['error']}. No results are reported for a partial run.")
                data = reply.json()
                answer = data["choices"][0]["message"]["content"]
                if data["cache_hit"]:
                    wrong += group not in answered_by.get(answer, set())
                else:
                    answered_by.setdefault(answer, set()).add(group)
                    time.sleep(pause)
            stats = client.get("/v1/cache/stats", headers=headers).json()
    hits = stats["exact_hits"] + stats["semantic_hits"]
    return {"mode": mode, "requests": len(items), "average": sum(latencies) / len(latencies),
            "p95": percentile(latencies, 0.95), "exact": stats["exact_hits"], "semantic": stats["semantic_hits"],
            "ratio": 100 * hits / len(items), "calls": len(items) - hits, "wrong": wrong,
            "saved": stats["estimated_cost_saved_usd"], "tokens": stats["tokens_saved"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", metavar="MODEL", help="a configured model route, such as groq/default")
    parser.add_argument("--groups", type=int, default=3, help="question groups to use in live mode (default 3)")
    parser.add_argument("--pause", type=float, default=6, help="seconds between live calls (default 6)")
    options = parser.parse_args()

    groups = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    settings = load_settings()
    if options.live:
        if settings.mode != "live" or options.live not in settings.models:
            raise SystemExit("Set GATEWAY_MODE=live, GATEWAY_DEMO=false and that provider's key in .env first.")
        groups, model, pause = groups[:options.groups], options.live, options.pause
        print(f"This makes at most {3 * len(workload(groups))} calls to {settings.models[model].name}.")
    else:
        # Fixed settings, so results don't depend on what is in your .env.
        model, pause = "gemini/default", 0
        settings = replace(settings, mode="mock", demo=False, models={
            model: Model(model, "gemini", "mock-gemini", Decimal("0.30"), Decimal("2.50"))})
    settings = replace(settings, admin_token=ADMIN, redis_url="", rate_limit=10000, cache_ttl=3600)
    embedder = load_embedder()
    items = workload(groups)
    results = [run(settings, embedder, mode, model, items, pause) for mode in ("off", "exact", "semantic")]

    print(f"\n{len(items)} questions, threshold {settings.similarity_threshold}, {settings.mode} mode\n")
    print("| Cache mode | Avg ms | p95 ms | Exact hits | Semantic hits | Hit ratio | Provider calls | Wrong hits | Tokens saved | Est. saved |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        saved = f"${Decimal(r['saved']):.6f}" if r["saved"] is not None else "-"
        print(f"| {r['mode']} | {r['average']:.0f} | {r['p95']:.0f} | {r['exact']} | {r['semantic']} | "
              f"{r['ratio']:.0f}% | {r['calls']} | {r['wrong']} | {r['tokens']} | {saved} |")


if __name__ == "__main__":
    main()
