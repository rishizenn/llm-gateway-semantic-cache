import asyncio
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from app.services import chat_service
from app.services.single_flight import SingleFlight
from tests.helpers import GatewayCase


class SingleFlightTest(unittest.IsolatedAsyncioTestCase):
    async def test_one_client_leaving_does_not_stop_the_others(self):
        flights, calls = SingleFlight(), []

        async def work():
            calls.append(1)
            await asyncio.sleep(0.05)
            return "answer"
        first, second = (asyncio.create_task(flights.run("key", work)) for _ in range(2))
        await asyncio.sleep(0.01)
        first.cancel()
        self.assertEqual(await second, ("answer", True))
        self.assertEqual((len(calls), flights.running), (1, {}))

    async def test_failure_is_shared_then_forgotten(self):
        flights, calls = SingleFlight(), []

        async def work():
            calls.append(1)
            await asyncio.sleep(0.01)
            raise RuntimeError("down")
        results = await asyncio.gather(*(flights.run("key", work) for _ in range(3)), return_exceptions=True)
        self.assertTrue(all(isinstance(result, RuntimeError) for result in results))
        self.assertEqual(len(calls), 1)
        with self.assertRaises(RuntimeError):
            await flights.run("key", work)
        self.assertEqual(len(calls), 2)


class IdenticalRequestsTest(GatewayCase):
    options = {"rate_limit": 1000}

    def ask_together(self, count=20, keys=None, **options):
        """Sends requests at the same time. Returns (responses, number of provider calls)."""
        real, calls = chat_service.complete, []

        async def slow(client, config, model, *rest):
            calls.append(model.provider)
            await asyncio.sleep(0.5)
            return await real(client, config, model, *rest)
        keys = keys or [self.key["api_key"]]
        with patch.object(chat_service, "complete", side_effect=slow), ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(self.chat, "What is bread?", keys[i % len(keys)], **options) for i in range(count)]
            return [job.result().json() for job in jobs], len(calls)

    def test_identical_requests_make_one_call(self):
        answers, calls = self.ask_together(cache_mode="semantic")
        self.assertEqual(calls, 1)
        self.assertEqual(len({answer["choices"][0]["message"]["content"] for answer in answers}), 1)
        self.assertEqual(len({answer["id"] for answer in answers}), 20)
        types = Counter(answer["cache_type"] for answer in answers)
        self.assertEqual((types[None], types["shared"]), (1, 19))
        shared = next(answer for answer in answers if answer["cache_type"] == "shared")
        self.assertEqual((shared["cache_hit"], shared["usage"]["total_tokens"], shared["attempts"]), (True, 0, []))
        stats = self.get("/v1/cache/stats")
        self.assertEqual((stats["shared_hits"], stats["misses"], stats["hit_ratio_percent"]), (19, 1, 95.0))

    def test_clients_never_share(self):
        keys = [self.key["api_key"], self.create_key()["api_key"]]
        self.assertEqual(self.ask_together(10, keys, cache_mode="exact")[1], 2)

    def test_nothing_is_shared_when_caching_is_off(self):
        self.assertEqual(self.ask_together(5)[1], 5)


if __name__ == "__main__":
    unittest.main()
