# Fault Tolerance Implementation Plan

Goal: when a provider fails, users wait less and still get an answer.

## Change 1: Handle provider failures better (done)

**Problem:** if the selected provider hung, every request waited for the 20-second timeout before fallback.

| Part | Behaviour |
|---|---|
| Retry | One more try on the same provider after 0.1 to 0.5 s, only for a quick "unavailable" error |
| Timeout | Both tries share one 20-second limit |
| Circuit breaker | One per provider. After 5 failed tries in a row, across all requests, skip it for 10 s. Then one test request decides whether it is back |
| Fallback | A failed request moves to the next model straight away. It never waits for the 10 s to pass |

- Counted as failures: timeout, unavailable, invalid reply.
- Not counted and not retried: used-up quota, rejected request, wrong API key.
- With fallback off, the gateway returns an error instead of switching models.

Code: `app/llm/breaker.py`, and `ask_providers()` and `ask_provider()` in `app/services/chat_service.py`.
Tests: `tests/test_fault_tolerance.py`. Measurement: `scripts/outage_demo.py`.

## Change 2: Use the cache during fallback (done)

**Problem:** fallback answers were not saved, so a repeated question during an outage called the fallback provider every time.

- Save the answer under the model that wrote it, never under the selected model.
- Check the fallback model's saved answers before calling it.
- Keep a separate cache for each API key.

Code: `find_saved()` and `ask_providers()` in `app/services/chat_service.py`.
Tests: `tests/test_cache.py`.
