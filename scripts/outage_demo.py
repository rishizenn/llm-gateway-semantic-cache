"""What users wait when a provider hangs, with and without the circuit breaker.

Uses fake provider replies, so it is free and offline. Takes about a minute.
"""
import asyncio
from dataclasses import replace
from statistics import mean
from tempfile import TemporaryDirectory

import httpx
from fastapi.testclient import TestClient

from app.config import Model, Settings
from app.main import create_app


REQUESTS = 20
TIMEOUT = 2  # The real default is 20; a short one keeps the demo quick.
ADMIN = "outage-demo-admin-token-not-a-real-secret"
MODELS = {f"{name}/default": Model(f"{name}/default", name, name, None, None) for name in ("gemini", "groq")}
SETTINGS = Settings(
    mode="live", demo=False, admin_token=ADMIN, database_url="", redis_url="", rate_limit=1000, timeout=TIMEOUT,
    cache_ttl=0, models=MODELS, provider_keys=dict.fromkeys(("gemini", "groq"), "fake"), semantic_enabled=False)


def run(title: str, settings: Settings):
    down = True

    async def reply(request):
        if request.url.host == "api.groq.com":
            await asyncio.sleep(0.1)
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]})
        await asyncio.sleep(60 if down else 0.1)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}]})

    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        app = create_app(replace(settings, database_url=f"sqlite:///{folder}/demo.db"))
        with TestClient(app) as client:
            app.state.chat.client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
            key = client.post("/v1/keys", headers={"Authorization": f"Bearer {ADMIN}"}, json={"name": "Demo"})

            def ask():
                response = client.post(
                    "/v1/chat/completions", headers={"Authorization": f"Bearer {key.json()['api_key']}"},
                    json={"model": "gemini/default", "messages": [{"role": "user", "content": "Hello"}]})
                response.raise_for_status()
                return response.json()

            answers = [ask() for _ in range(REQUESTS)]
            times = [answer["latency_ms"] for answer in answers]
            slow = sum(time >= TIMEOUT * 1000 * 0.9 for time in times)
            print(f"{title}: {len(answers)}/{REQUESTS} answered, {slow} waited for the timeout, "
                  f"average {mean(times):.0f} ms, last request {times[-1]} ms")

            down = False
            client.portal.call(asyncio.sleep, app.state.chat.breakers["gemini"].seconds_left)
            print(f"  After Gemini recovers, the next answer comes from: {ask()['provider']}")


if __name__ == "__main__":
    print(f"Gemini hangs, Groq works. Timeout {TIMEOUT} s, {REQUESTS} requests one after another.\n")
    run("Breaker off", replace(SETTINGS, breaker_failures=10**9))
    run("Breaker on ", SETTINGS)
