"""Speed under steady traffic, and AI calls saved when identical questions arrive together.

The gateway runs in its own process and is called over real HTTP. The provider is fake and always takes
200 ms, so this is free and offline, and anything above 200 ms is time added by the gateway.
Takes about a minute.
"""
import asyncio
import math
import multiprocessing
import socket
import time
from dataclasses import replace
from tempfile import TemporaryDirectory

import httpx
import uvicorn

from app.main import create_app
from scripts.outage_demo import ADMIN, SETTINGS


PROVIDER_MS = 200
SECONDS = 10
RATES = (25, 50, 100)
TOGETHER = 50


class NoSingleFlight:
    async def run(self, key, work):
        return await work(), False


def serve(port: int, folder: str, single_flight: bool):
    """The gateway process."""
    app = create_app(replace(SETTINGS, database_url=f"sqlite:///{folder}/load.db", rate_limit=10**6, cache_ttl=60))

    async def reply(_):
        await asyncio.sleep(PROVIDER_MS / 1000)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}]})

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            app.state.chat.client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
            if not single_flight:
                app.state.chat.flights = NoSingleFlight()
    Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)).run()


class Gateway:
    def __init__(self, single_flight: bool = True):
        self.single_flight = single_flight

    async def __aenter__(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.process = multiprocessing.Process(target=serve, args=(port, self.folder.name, self.single_flight))
        self.process.start()
        self.client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False, limits=httpx.Limits(max_connections=1000))
        for _ in range(150):
            try:
                await self.client.get("/health")
                break
            except httpx.TransportError:
                await asyncio.sleep(0.2)
        key = await self.client.post("/v1/keys", headers={"Authorization": f"Bearer {ADMIN}"}, json={"name": "Load"})
        self.client.headers["Authorization"] = f"Bearer {key.json()['api_key']}"
        await asyncio.gather(*(self.ask("warm up") for _ in range(20)))
        return self

    async def __aexit__(self, *_):
        await self.client.aclose()
        self.process.terminate()
        self.process.join()
        self.folder.cleanup()

    async def ask(self, question: str, cache_mode: str = "off") -> tuple[float, dict | None]:
        """Returns (milliseconds, answer). The answer is None if the request failed."""
        started = time.perf_counter()
        try:
            response = await self.client.post("/v1/chat/completions", json={
                "model": "gemini/default", "cache_mode": cache_mode,
                "messages": [{"role": "user", "content": question}]})
            answer = response.json() if response.status_code == 200 else None
        except httpx.TransportError:
            answer = None
        return (time.perf_counter() - started) * 1000, answer


async def steady(gateway: Gateway, rate: int):
    """Sends on schedule even when replies are slow, like real users who don't wait for each other."""
    started, jobs = time.perf_counter(), []
    for number in range(rate * SECONDS):
        await asyncio.sleep(max(0, started + number / rate - time.perf_counter()))
        jobs.append(asyncio.create_task(gateway.ask(f"Question {number}")))
    results = await asyncio.gather(*jobs)
    took = time.perf_counter() - started
    times = sorted(ms for ms, answer in results if answer)
    failed = len(results) - len(times)
    p50, p95 = (times[math.ceil(share * len(times)) - 1] - PROVIDER_MS for share in (0.5, 0.95))
    print(f"| {rate} | {len(results)} | {failed} | {len(times) / took:.0f} | {p50:.0f} | {p95:.0f} |", flush=True)


async def together(single_flight: bool):
    async with Gateway(single_flight) as gateway:
        results = await asyncio.gather(*(gateway.ask("The same question", "exact") for _ in range(TOGETHER)))
    answers = [answer for _, answer in results if answer]
    calls = sum(not answer["cache_hit"] for answer in answers)
    print(f"| {'on' if single_flight else 'off'} | {len(answers)} of {TOGETHER} | {calls} |", flush=True)


async def main():
    print(f"Steady traffic for {SECONDS} s each, cache off\n")
    print("| Requests per second | Sent | Failed | Answered per second | Added p50 ms | Added p95 ms |\n|---|---|---|---|---|---|")
    async with Gateway() as gateway:
        for rate in RATES:
            await steady(gateway, rate)
    print(f"\n{TOGETHER} identical new questions at the same moment\n\n| Single-flight | Answered | AI calls |\n|---|---|---|")
    for single_flight in (False, True):
        await together(single_flight)


if __name__ == "__main__":
    asyncio.run(main())
