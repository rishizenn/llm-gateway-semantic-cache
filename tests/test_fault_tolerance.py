import asyncio
import unittest
from unittest.mock import patch

import httpx

from app.config import Model
from app.llm.breaker import CircuitBreaker
from tests.helpers import GatewayCase


HOSTS = {"generativelanguage.googleapis.com": "gemini", "api.groq.com": "groq"}
GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "Gemini text"}]}, "finishReason": "STOP"}]}
GROQ_OK = {"choices": [{"message": {"content": "Groq text"}, "finish_reason": "stop"}]}


class CircuitBreakerTest(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.breaker = CircuitBreaker(3, 10, clock=lambda: self.now)

    def fail(self, times):
        for _ in range(times):
            self.breaker.finish(self.breaker.start(), False)

    def test_opens_only_after_failures_in_a_row(self):
        self.fail(2)
        self.breaker.finish(self.breaker.start(), True)
        self.fail(2)
        self.assertEqual(self.breaker.status, "ok")
        self.fail(1)
        self.assertEqual((self.breaker.status, self.breaker.seconds_left), ("skipped", 10))
        self.assertIsNone(self.breaker.start())

    def test_one_test_request_decides(self):
        self.fail(3)
        self.now = 10
        self.assertEqual(self.breaker.status, "testing")
        ticket = self.breaker.start()
        self.assertIsNone(self.breaker.start(), "only one test request at a time")
        self.breaker.finish(ticket, False)
        self.assertEqual(self.breaker.seconds_left, 10)
        self.now = 20
        self.breaker.finish(self.breaker.start(), True)
        self.assertEqual(self.breaker.status, "ok")

    def test_inconclusive_test_request_lets_the_next_one_try(self):
        self.fail(3)
        self.now = 10
        self.breaker.finish(self.breaker.start(), None)
        self.assertEqual(self.breaker.status, "testing")
        self.assertIsNotNone(self.breaker.start())

    def test_late_results_are_ignored(self):
        late = self.breaker.start()
        self.fail(3)
        self.breaker.finish(late, True)
        self.assertEqual(self.breaker.status, "skipped")


@patch("app.services.chat_service.RETRY_WAIT", (0, 0))
class FaultToleranceTest(GatewayCase):
    options = {
        "mode": "live", "demo": False, "breaker_skip_seconds": 10,
        "provider_keys": {"gemini": "stub", "groq": "stub"},
        "models": {f"{name}/default": Model(f"{name}/default", name, name, None, None) for name in ("gemini", "groq")},
    }

    def setUp(self):
        super().setUp()
        self.calls = []
        self.gemini = []  # Gemini's next replies: a status code or "hang". Empty means it works.
        self.groq = 200
        chat = self.app.state.chat
        chat.client = httpx.AsyncClient(transport=httpx.MockTransport(self.reply))
        self.breaker = chat.breakers["gemini"]
        self.now = 0
        self.breaker.clock = lambda: self.now

    async def reply(self, request):
        provider = HOSTS[request.url.host]
        self.calls.append(provider)
        if provider == "groq":
            return httpx.Response(self.groq, json=GROQ_OK)
        status = self.gemini.pop(0) if self.gemini else 200
        if status == "hang":
            await asyncio.sleep(60)
        return httpx.Response(status, json=GEMINI_OK)

    def ask(self, **options):
        return self.chat(model="gemini/default", **options)

    def statuses(self, response):
        return [attempt["status"] for attempt in response.json()["attempts"]]

    def test_brief_error_is_retried_on_the_same_provider(self):
        self.gemini = [500]
        response = self.ask()
        self.assertEqual((response.json()["provider"], response.json()["fallback"]), ("gemini", False))
        self.assertEqual(self.statuses(response), ["provider_unavailable", "success"])

    def test_quota_and_bad_requests_are_not_retried_or_counted(self):
        self.gemini = [429] * 6
        for _ in range(6):
            self.assertEqual(self.statuses(self.ask()), ["provider_rate_limited", "success"])
        self.gemini = [400] * 6
        for _ in range(6):
            self.assertEqual(self.statuses(self.ask()), ["provider_rejected_request"])
        self.assertEqual((self.breaker.status, self.breaker.failures), ("ok", 0))

    def test_timeout_goes_straight_to_fallback(self):
        self.gemini = ["hang"]
        response = self.ask()
        self.assertEqual(self.statuses(response), ["provider_timeout", "success"])
        self.assertEqual(self.breaker.failures, 1)
        self.assertLess(response.json()["latency_ms"], 3500)

    def test_retry_shares_the_time_limit(self):
        # The limit is 2 s. After 1.5 s too little is left, so there is no second try.
        async def slow_error(request):
            if HOSTS[request.url.host] == "gemini":
                await asyncio.sleep(1.5)
                return httpx.Response(500)
            return httpx.Response(200, json=GROQ_OK)
        self.app.state.chat.client = httpx.AsyncClient(transport=httpx.MockTransport(slow_error))
        self.assertEqual(self.statuses(self.ask()), ["provider_unavailable", "success"])

    def test_outage_is_skipped_until_the_provider_recovers(self):
        self.gemini = [500] * 5
        for expected in (["provider_unavailable"] * 2, ["provider_unavailable"] * 2, ["provider_unavailable"]):
            response = self.ask()
            self.assertEqual(self.statuses(response), [*expected, "success"])
            self.assertEqual(response.json()["model"], "groq/default")
        self.assertEqual(self.client.get("/health").json()["providers"], {"gemini": "skipped", "groq": "ok"})

        self.calls.clear()
        self.assertEqual(self.statuses(self.ask()), ["circuit_open", "success"])
        self.assertEqual(self.calls, ["groq"])

        self.now = 10
        self.assertEqual(self.ask().json()["provider"], "gemini")
        self.assertEqual(self.client.get("/health").json()["providers"]["gemini"], "ok")

    def test_no_model_switch_when_fallback_is_off(self):
        self.gemini = [500] * 5
        for _ in range(3):
            self.ask(allow_fallback=False)
        self.calls.clear()
        self.now = 4
        response = self.ask(allow_fallback=False)
        self.assertEqual((response.status_code, response.json()["error"]), (503, "circuit_open"))
        self.assertEqual(response.headers["Retry-After"], "6")
        self.assertEqual(self.calls, [])

    def test_real_failure_is_reported_over_skipped(self):
        self.gemini = [500] * 5
        for _ in range(3):
            self.ask()
        self.groq = 429
        self.assertEqual(self.ask().json()["error"], "provider_rate_limited")

    def test_cancelled_test_request_frees_the_slot(self):
        self.gemini = [500] * 5
        for _ in range(3):
            self.ask()
        self.now = 10
        self.gemini = ["hang"]
        chat, model = self.app.state.chat, self.settings.models["gemini/default"]

        async def cancel():
            from app.schemas import CompletionRequest
            from app.services.chat_service import Trace
            body = CompletionRequest(model=model.alias, messages=[{"role": "user", "content": "Hello"}])
            task = asyncio.create_task(chat.ask_providers(Trace(body, None), model))
            await asyncio.sleep(0.1)
            self.assertTrue(self.breaker.test_running)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.client.portal.call(cancel)
        self.assertFalse(self.breaker.test_running)
        self.assertEqual(self.ask().json()["provider"], "gemini")


if __name__ == "__main__":
    unittest.main()
