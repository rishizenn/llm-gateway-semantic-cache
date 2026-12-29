import json
import unittest
from dataclasses import replace
from decimal import Decimal

import httpx
from fastapi.testclient import TestClient

from app.config import DEMO_KEY, Model
from app.llm.base import ProviderError
from app.llm.router import complete, plan_routes
from app.main import create_app
from app.schemas import CompletionRequest
from tests.helpers import ADMIN, FakeEmbedder, GatewayCase, bearer, settings


class GatewayTest(GatewayCase):
    def test_key_lifecycle_and_usage_isolation(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/assets/dashboard.js").status_code, 200)
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        self.assertEqual(self.client.get("/v1/keys", headers=bearer(self.key["api_key"])).status_code, 403)
        self.assertEqual(self.chat().status_code, 200)
        second = self.create_key()
        self.assertEqual(self.client.get("/v1/usage", headers=bearer(second["api_key"])).json()["requests"], 0)
        listed = self.client.get("/v1/keys", headers=bearer(ADMIN)).json()
        self.assertNotIn(self.key["api_key"], str(listed))
        self.assertEqual(self.client.delete(f"/v1/keys/{self.key['id']}", headers=bearer(ADMIN)).status_code, 204)
        self.assertEqual(self.chat().status_code, 401)

    def test_routing_usage_and_fallback_pricing(self):
        first = self.chat()
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["model"], "openai/default")
        recovered = self.chat(simulate="timeout")
        self.assertEqual(recovered.status_code, 200, recovered.text)
        body = recovered.json()
        self.assertEqual(body["model"], "gemini/default")
        self.assertTrue(body["fallback"])
        self.assertEqual([attempt["status"] for attempt in body["attempts"]], ["provider_timeout", "success"])
        usage = body["usage"]
        expected = (usage["prompt_tokens"] * Decimal("0.3") + usage["completion_tokens"] * Decimal("2.5")) / 1_000_000
        self.assertEqual(Decimal(body["estimated_cost_usd"]), expected)
        report = self.client.get("/v1/usage", headers=bearer(self.key["api_key"])).json()
        self.assertEqual(report["fallbacks"], 1)
        self.assertEqual(report["requests"], 2)
        self.assertEqual(report["provider_tokens"], first.json()["usage"]["total_tokens"] + usage["total_tokens"])

    def test_failure_paths(self):
        rejected = self.chat(simulate="bad_request")
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(len(rejected.json()["attempts"]), 1)
        self.assertEqual(self.chat(simulate="timeout", allow_fallback=False).status_code, 504)
        outage = self.chat(simulate="outage")
        self.assertEqual(outage.status_code, 503)
        # Each provider gets one retry.
        self.assertEqual([attempt["model"] for attempt in outage.json()["attempts"]],
                         ["openai/default"] * 2 + ["gemini/default"] * 2)
        self.assertEqual(self.chat(model="unconfigured").status_code, 404)
        self.assertEqual(self.chat(messages=[{"role": "assistant", "content": "Invalid"}]).status_code, 422)

    def test_malformed_requests_are_rejected(self):
        messages = '"messages":[{"role":"user","content":"Hi"}]'
        for body in ("", "{", "[]", '{"model":"openai/default"}', '{"model":"openai/default","temperature":NaN,%s}' % messages,
                     '{"model":"openai/default","max_tokens":0,%s}' % messages, '{"model":"openai/default","extra":1,%s}' % messages,
                     '{"model":"openai/default","messages":[{"role":"user","content":"\\ud83d"}]}', "[" * 100_000):
            with self.subTest(body[:60]):
                response = self.client.post("/v1/chat/completions", content=body, headers={
                    **bearer(self.key["api_key"]), "Content-Type": "application/json"})
                self.assertIn(response.status_code, (400, 422))

    def test_cache_counts_only_fresh_provider_usage(self):
        original = self.chat(cache_mode="exact").json()
        replay = self.chat(cache_mode="exact").json()
        self.assertFalse(original["cache_hit"])
        self.assertTrue(replay["cache_hit"])
        self.assertEqual(replay["choices"], original["choices"])
        self.assertEqual(replay["usage"]["total_tokens"], 0)
        report = self.client.get("/v1/usage", headers=bearer(self.key["api_key"])).json()
        self.assertEqual(report["cache"]["exact_hits"], 1)
        self.assertEqual(report["cache"]["tokens_saved"], original["usage"]["total_tokens"])
        self.assertEqual(report["cache"]["hit_ratio_percent"], 50.0)
        self.assertEqual(Decimal(report["cache"]["estimated_cost_saved_usd"]), Decimal(original["estimated_cost_usd"]))
        self.assertEqual(report["provider_tokens"], original["usage"]["total_tokens"])
        for _ in range(2):
            demo = self.client.post("/v1/chat/completions", headers=bearer(DEMO_KEY), json={
                "model": "openai/default", "messages": [{"role": "user", "content": "Demo"}], "cache_mode": "semantic",
            })
            self.assertEqual(demo.status_code, 200, demo.text)
            self.assertFalse(demo.json()["cache_hit"])

    def test_rate_limit_returns_reset(self):
        with TestClient(create_app(replace(self.settings, rate_limit=1), FakeEmbedder())) as client:
            key = client.post("/v1/keys", headers=bearer(ADMIN), json={"name": "Limited"}).json()["api_key"]
            body = {"model": "gemini/default", "messages": [{"role": "user", "content": "Hello"}]}
            for _ in range(3):
                response = client.post("/v1/chat/completions", headers=bearer(key), json=body)
                if response.status_code == 429:
                    break
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.json()["error"], "gateway_rate_limited")
            self.assertEqual(response.headers["X-RateLimit-Remaining"], "0")
            self.assertIn(int(response.headers["Retry-After"]), range(1, 61))


class ProviderContractTest(unittest.IsolatedAsyncioTestCase):
    async def test_live_adapters_with_stubbed_http(self):
        config = replace(settings("sqlite://"), mode="live", demo=False,
                         provider_keys={"openai": "stub-openai", "gemini": "stub-gemini"})
        request = CompletionRequest.model_validate({
            "model": "openai/default",
            "messages": [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hello"}],
        })

        def reply(outgoing):
            payload = json.loads(outgoing.content)
            if outgoing.url.host == "api.openai.com":
                self.assertEqual(outgoing.headers["Authorization"], "Bearer stub-openai")
                self.assertEqual(payload["max_completion_tokens"], 1024)
                return httpx.Response(200, json={
                    "choices": [{"message": {"content": "OpenAI text"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                })
            self.assertEqual(outgoing.url.host, "generativelanguage.googleapis.com")
            self.assertEqual(outgoing.headers["x-goog-api-key"], "stub-gemini")
            self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "Be brief")
            return httpx.Response(200, json={
                "candidates": [{"content": {"parts": [{"text": "Gemini text"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "thoughtsTokenCount": 3,
                                  "totalTokenCount": 10},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            openai = await complete(client, config, config.models["openai/default"], request, True)
            gemini = await complete(client, config, config.models["gemini/default"], request, True)
        self.assertEqual((openai.text, openai.usage.total_tokens), ("OpenAI text", 7))
        self.assertEqual((gemini.text, gemini.usage.completion_tokens), ("Gemini text", 5))

    async def ask(self, provider, name, reply, **options):
        alias = f"{provider}/default"
        config = settings(mode="live", demo=False, provider_keys={provider: "stub-key"},
                          models={alias: Model(alias, provider, name, None, None)})
        request = CompletionRequest.model_validate(
            {"model": alias, "messages": [{"role": "user", "content": "Hello"}], **options})
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            return await complete(client, config, config.models[alias], request, True)

    async def test_free_providers_share_the_openai_format(self):
        for provider, name, url, limit in [
            ("groq", "openai/gpt-oss-20b", "https://api.groq.com/openai/v1/chat/completions", "max_completion_tokens"),
            ("openrouter", "some/model:free", "https://openrouter.ai/api/v1/chat/completions", "max_tokens"),
        ]:
            with self.subTest(provider):
                def reply(outgoing):
                    payload = json.loads(outgoing.content)
                    self.assertEqual(str(outgoing.url), url)
                    self.assertEqual(outgoing.headers["Authorization"], "Bearer stub-key")
                    self.assertEqual((payload["model"], payload[limit], payload["temperature"]), (name, 50, 0.2))
                    return httpx.Response(200, json={
                        "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]})
                result = await self.ask(provider, name, reply, max_tokens=50, temperature=0.2)
                self.assertEqual((result.text, result.usage), ("Hi", None))

    async def test_provider_errors_are_classified(self):
        for status, code, retryable in [
            (429, "provider_rate_limited", True), (402, "provider_rate_limited", True),
            (500, "provider_unavailable", True), (504, "provider_timeout", True),
            (401, "provider_configuration_error", False), (400, "provider_rejected_request", False),
            (200, "provider_invalid_response", True),
        ]:
            with self.subTest(status), self.assertRaises(ProviderError) as caught:
                await self.ask("groq", "m", lambda _: httpx.Response(status, json={"error": {}}))
            self.assertEqual((caught.exception.code, caught.exception.retryable), (code, retryable))

    def test_live_fallback_is_limited_and_never_paid(self):
        models = {f"{p}/default": Model(f"{p}/default", p, p, None, None)
                  for p in ("gemini", "groq", "openrouter", "openai")}
        config = settings(models=models)
        self.assertEqual(len(plan_routes(config, models["openai/default"], True)), 3)
        live = replace(config, mode="live", models={k: models[k] for k in ("gemini/default", "openai/default")})
        self.assertEqual([m.provider for m in plan_routes(live, models["gemini/default"], True)], ["gemini"])
