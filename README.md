# LLM Gateway with Semantic Caching

One API in front of several LLM providers. It checks who is calling, limits how often, and reuses saved answers, including for questions that are **worded differently but mean the same thing**.

Python 3.12, FastAPI, SQLAlchemy, Redis, PostgreSQL + pgvector (or SQLite), and a small embedding model that runs locally.

## Request flow

```mermaid
flowchart TD
    A[Client request] --> B{Valid key?}
    B -- no --> B1[401]
    B -- yes --> C{Under rate limit?}
    C -- no --> C1[429]
    C -- yes --> D{Exact cache hit?}
    D -- yes --> R[Return answer]
    D -- no --> E[Turn question into 384 numbers]
    E --> F{Similar enough and safe?}
    F -- yes --> R
    F -- no --> G["Call provider, with fallback"]
    G --> H[Save to both caches] --> R
```

Every request that passes the key and validation checks writes one log row, without the prompt or the answer.

## Run it (Windows, no Docker needed)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env    # then set GATEWAY_ADMIN_TOKEN
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the dashboard or http://127.0.0.1:8000/docs for the API. The default **mock** mode uses fake answers, so it is free and offline. The first start downloads the embedding model (about 90 MB) in the background.

Values in `.env` take priority over variables already set in the terminal. Restart the app after changing them.

## Run it with Docker (PostgreSQL + pgvector + Redis)

```powershell
docker compose up --build -d      # start; reads your .env
docker compose logs gateway       # look here if something fails
docker compose down               # stop and keep the data
```

Wait until http://127.0.0.1:8000/health shows `"semantic_cache":"ready"`. The database is separate from the SQLite file, so create a new gateway key.

## See semantic caching work

1. Open **Manage gateway keys**, paste `GATEWAY_ADMIN_TOKEN` from `.env`, create a key and click **Use in playground**.
2. Leave **Cache mode** on **Smart cache**, which is `semantic` in the API.
3. Ask `What is a linked list?`: a miss, answered by the provider.
4. Ask it again: an **exact hit**.
5. Ask `Explain what a linked list is`: a **semantic hit** with a score.
6. Ask `How do I bake bread?`: a miss.

## Free live providers

Set `GATEWAY_MODE=live`, `GATEWAY_DEMO=false`, and at least one key in `.env`. Restart afterwards.

| Route | Default model |
|---|---|
| `gemini/default` | `gemini-3.5-flash-lite` |
| `groq/default` | `openai/gpt-oss-20b` |
| `openrouter/default` | `google/gemma-4-31b-it:free` |

- The gateway refuses any OpenRouter model that doesn't end in `:free`, and automatic fallback never chooses OpenAI, which is paid.
- Whether a Gemini or Groq call is free depends on your account, so don't add billing to those accounts.
- Free models and quotas change. Check each provider's console.
- Don't send private data: free tiers may use prompts to improve their products.

## API

Send `Authorization: Bearer <gateway-key>`, or the admin token for `/v1/keys`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | Ask a question |
| GET | `/v1/models` | List routes |
| GET | `/v1/cache/stats` | Your hits, misses, hit ratio and savings |
| DELETE | `/v1/cache` | Clear your own saved answers |
| GET | `/v1/usage` | Your usage, latency (average and p95) and recent requests |
| POST, GET, DELETE | `/v1/keys` | Manage client keys (admin) |
| GET | `/health` | Status of the database, Redis and embedding model |

```json
{
  "model": "gemini/default",
  "messages": [{"role": "user", "content": "What is a linked list?"}],
  "cache_mode": "semantic"
}
```

| `cache_mode` | In the dashboard | Reuses answers for |
|---|---|---|
| `semantic` | Smart cache (selected by default) | Identical questions first, then questions with the same meaning |
| `exact` | Exact only | Identical questions only. Use it when a close match is not good enough |
| `off` (API default) | Off | Nothing. Use it for anything that changes quickly, such as news or prices |

Optional: `temperature`, `max_tokens`, `allow_fallback`, `stream`. Responses include `cache_hit`, `cache_type` and `similarity_score`.

### Streaming

With `"stream": true`, words arrive as the provider writes them, as server-sent events in OpenAI's chunk format ending in `[DONE]`. The last chunk adds a `gateway` object with the cache, fallback and timing details.

- **Before the first words**, a failing provider is retried or replaced, and the client never notices.
- **After the first words**, switching would mix two different answers. The stream ends with an `error` event instead, and without `[DONE]`.
- If the client disconnects, the provider request is closed.
- Only complete answers are saved. Streams and normal requests share the same cache, and a cache hit can be streamed too.

## When is an answer reused?

A saved answer is reused only for the **same client, provider, model, system prompt, temperature and max tokens**, before it expires. Semantic reuse also needs:

- a similarity score of at least `SIMILARITY_THRESHOLD` (0.90)
- the same numbers, negations and direction, and no opposite words (`app/cache/safety.py`)
- a single question of at most 250 characters. Conversations use exact matching only.

Failed and cut-off answers are never saved.

A fallback answer is saved under the model that wrote it, never under the model you selected. If the selected model fails again, the gateway checks the fallback model's saved answers before calling it, so a repeated question during an outage doesn't use more quota. The response then shows both `fallback: true` and `cache_hit: true`.

### Why the safety checks exist

Embeddings capture topic better than detail. "Convert Celsius to Fahrenheit" and "Convert Fahrenheit to Celsius" score 0.995, so no threshold can separate them.

| Threshold | Correct reuse (of 20) | Wrong reuse, threshold only (of 20) | Wrong reuse, with checks (of 20) |
|---|---|---|---|
| 0.80 | 20 | 5 | 4 |
| 0.85 | 19 | 3 | 2 |
| **0.90** | **18** | **2** | **1** |
| 0.95 | 10 | 2 | 1 |

These pairs (`data/holdout_pairs.json`) were not used to write the rules measured here, and the "different" ones are deliberately tricky. The one error at 0.90 led to one more rule, so the script now shows 0. That set is small and no longer unseen, so **wrong reuse is reduced, not eliminated**. The data the rules were based on is in `data/threshold_pairs.json`.

## Benchmark

**Real provider:** Groq `openai/gpt-oss-20b`, 12 questions about 3 topics (3 wordings each plus one exact repeat), short answers, run from a home PC on SQLite on 27 December 2026.

| Cache mode | Avg ms | p95 ms | Exact hits | Semantic hits | Hit ratio | Provider calls | Wrong hits |
|---|---|---|---|---|---|---|---|
| off | 517 | 636 | 0 | 0 | 0% | 12 | 0 |
| exact | 384 | 604 | 3 | 0 | 25% | 9 | 0 |
| semantic | 224 | 649 | 3 | 4 | 58% | 5 | 0 |

**Mock provider:** 40 questions, including look-alikes, with a fixed fake delay of 190 ms. This is a larger test of cache behaviour, not of speed.

| Cache mode | Exact hits | Semantic hits | Hit ratio | Provider calls | Wrong hits |
|---|---|---|---|---|---|
| off | 0 | 0 | 0% | 40 | 0 |
| exact | 12 | 0 | 30% | 28 | 0 |
| semantic | 9 | 11 | 50% | 20 | 0 |

How to read this:

- The live run is small, so treat it as an example. With 12 requests, p95 is simply the slowest one.
- p95 doesn't improve, because a cache can't speed up the questions it misses.
- The questions were chosen to include repeats. Real hit ratios depend on how often your users repeat themselves.

```powershell
.\.venv\Scripts\python.exe -m scripts.similarity_demo                    # see embeddings and scores
.\.venv\Scripts\python.exe -m scripts.evaluate_threshold holdout         # threshold table
.\.venv\Scripts\python.exe -m scripts.benchmark                          # mock, free
.\.venv\Scripts\python.exe -m scripts.benchmark --live groq/default      # uses your quota
.\.venv\Scripts\python.exe -m scripts.outage_demo                        # provider outage, free
.\.venv\Scripts\python.exe -m scripts.load_test                          # traffic and identical questions, free
```

## Load test

`scripts/load_test.py` runs the gateway in its own process on SQLite and calls it over HTTP, from the same home PC. The provider is fake and always takes 200 ms, so "added" is the gateway's own time, including any waiting in line. Requests are sent on schedule for 10 seconds, even when replies are slow. Caching is off.

| Requests per second | Failed | Added p50 | Added p95 |
|---|---|---|---|
| 25 | 0 of 250 | 16 ms | 43 ms |
| 50 | 0 of 500 | 23 ms | 54 ms |
| 100 | 0 of 1000 | 19 ms | 89 ms |

**What it found:** the first run could not keep up with 100 requests per second (added p95: 5934 ms). Turning off the log write made the delay disappear, so the cause was SQLite blocking on one log row per request. Switching SQLite to write-ahead logging fixed it (`app/database/connection.py`).

**Identical questions:** 50 copies of a new question sent at the same moment, with exact caching on.

| Single-flight | Answered | AI calls |
|---|---|---|
| off | 50 of 50 | 21 |
| **on** | 50 of 50 | **1** |

The first request calls the provider, and the others wait and share its answer (`cache_type: "shared"`). Only requests with the same client and settings share, and only when caching is on. Streams don't share.

## If something fails

| Failure | What happens |
|---|---|
| Redis down | Exact cache is skipped, rate limiting continues in memory. Tested by stopping the container: the first request took about 1 second, the next 8 ms, and it recovered by itself |
| Embedding model or vector search fails | Treated as a cache miss |
| Log row can't be written | The answer is still returned |
| Provider has a brief error | One retry on the same provider, then another provider is tried: up to 3 providers within about 40 seconds |
| Provider stays down | After 5 failed tries in a row it is skipped for 10 seconds, then one test request checks if it is back |
| Database down | 503, because client keys are checked there |
| Gemini stops because its answer is too close to existing text | Another provider is tried, unless words were already streamed. Safety blocks never fall back |
| Provider fails partway through a stream | The stream ends with an `error` event, and the partial answer is not saved |

### Provider outages

Without a circuit breaker, every request waits for a hanging provider before falling back. `scripts/outage_demo.py` measures this with fake providers: Gemini hangs, Groq works, and 20 requests are sent one after another. The timeout is shortened to 2 seconds (the default is 20).

| Circuit breaker | Answered | Waited for the timeout | Average wait |
|---|---|---|---|
| off | 20 of 20 | 20 | 2117 ms |
| **on** | 20 of 20 | **5** | **607 ms** |

- Only timeouts, "unavailable" errors and invalid replies count as failures. A used-up quota or a bad request doesn't mean the provider is down.
- Timeouts are not retried, because the user has already waited.
- `/health` shows each provider as `ok`, `skipped` or `testing`.
- Change the limits with `BREAKER_FAILURES` and `BREAKER_SKIP_SECONDS`.

## Code map

| Folder | Job |
|---|---|
| `app/api/` | HTTP routes: read the request, call a service |
| `app/gateway/` | Authentication and rate limiting |
| `app/services/` | `chat_service.py` is the main flow; `streaming.py` sends answers word by word; `single_flight.py` joins identical requests; `analytics_service.py` builds reports |
| `app/cache/` | Keys, exact cache, semantic cache, safety checks |
| `app/embeddings/` | Text to numbers |
| `app/llm/` | Provider adapters, routing, circuit breaker, mock provider |
| `app/database/` | Tables and connection |

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Set `TEST_DATABASE_URL` and `TEST_REDIS_URL` to run the same tests on PostgreSQL (with pgvector) and Redis.

## Known limits

- The circuit breaker counts failures in a row, so a provider that fails only some of the time may never be skipped. Each gateway process also keeps its own count.
- Single-flight works inside one gateway process. Several gateway processes could each make one call.
- Streams don't use single-flight, so identical streams arriving together each call the provider.
- The load test uses one PC, SQLite and a fake provider. It does not show what a production setup could handle.
- The fixed-window rate limiter allows a burst across a minute boundary.
- The embedding model is built for English.
- Tables are created at startup; there are no schema migrations.
- Vector search checks every eligible row. Add an HNSW index if one client stores many thousands of answers.
