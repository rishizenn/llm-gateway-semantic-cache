"""Exact and semantic caching, including the guide's functional test cases."""
import unittest
from datetime import timedelta
from unittest.mock import patch

from sqlalchemy import update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.cache.safety import same_details
from app.config import DEMO_KEY
from app.database.models import CachedResponse, utc_now
from app.services import chat_service
from tests.helpers import GatewayCase


QUESTION = "What is database indexing?"
REWORDED = "Explain indexing in a database"


class SemanticCacheTest(GatewayCase):
    def ask(self, prompt, **options):
        response = self.chat(prompt, **{"cache_mode": "semantic", **options})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_miss_then_exact_then_semantic(self):
        first = self.ask(QUESTION)
        self.assertEqual((first["cache_hit"], first["cache_type"]), (False, None))
        repeat = self.ask(QUESTION)
        self.assertEqual((repeat["cache_type"], repeat["similarity_score"]), ("exact", None))
        self.assertEqual(self.embedder.calls, 1, "an exact hit must not compute an embedding")
        reworded = self.ask(REWORDED)
        self.assertEqual(reworded["cache_type"], "semantic")
        self.assertGreaterEqual(reworded["similarity_score"], 0.9)
        self.assertEqual(reworded["choices"], first["choices"])
        self.assertEqual((reworded["attempts"], reworded["usage"]["total_tokens"]), ([], 0))
        stats = self.get("/v1/cache/stats")
        self.assertEqual((stats["exact_hits"], stats["semantic_hits"], stats["misses"]), (1, 1, 1))
        self.assertEqual(stats["hit_ratio_percent"], 66.7)
        self.assertEqual(stats["tokens_saved"], 2 * first["usage"]["total_tokens"])
        self.assertEqual(stats["semantic_entries"], 1)

    def test_unrelated_question_misses(self):
        self.ask(QUESTION)
        self.assertFalse(self.ask("How do I bake bread?")["cache_hit"])

    def test_exact_mode_ignores_similar_questions(self):
        self.ask(QUESTION)
        self.assertFalse(self.ask(REWORDED, cache_mode="exact")["cache_hit"])
        self.assertFalse(self.ask(QUESTION, cache_mode="off")["cache_hit"])

    def test_other_clients_and_settings_never_share(self):
        self.ask(QUESTION)
        other = self.create_key()["api_key"]
        system = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": REWORDED}]
        for options in ({"key": other}, {"model": "gemini/default"}, {"temperature": 0.2},
                        {"max_tokens": 99}, {"messages": system}):
            with self.subTest(**options):
                self.assertFalse(self.ask(REWORDED, **options)["cache_hit"])
                exact = {"cache_mode": "exact", **options}
                if "messages" not in options:
                    self.assertFalse(self.ask(QUESTION, **exact)["cache_hit"])

    def test_fallback_option_does_not_split_the_cache(self):
        self.ask(QUESTION)
        self.assertEqual(self.ask(QUESTION, allow_fallback=False)["cache_type"], "exact")

    def test_expired_answers_are_ignored(self):
        self.ask(QUESTION)
        with Session(self.app.state.engine) as session:
            session.execute(update(CachedResponse).values(expires_at=utc_now() - timedelta(seconds=1)))
            session.commit()
        self.assertFalse(self.ask(REWORDED)["cache_hit"])

    def test_opposite_question_is_rejected_despite_high_score(self):
        self.ask("How do I enable dark mode?")
        self.assertFalse(self.ask("How do I disable dark mode?")["cache_hit"])

    def test_conversations_and_long_prompts_skip_semantic_matching(self):
        self.ask(QUESTION)
        history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                   {"role": "user", "content": REWORDED}]
        self.assertFalse(self.ask("", messages=history)["cache_hit"])
        self.assertFalse(self.ask("index " * 60)["cache_hit"])
        self.assertEqual(self.embedder.calls, 1)

    def test_incomplete_and_failed_answers_are_not_saved(self):
        self.ask(QUESTION, max_tokens=2)  # cut off by the limit
        self.assertFalse(self.ask(QUESTION, max_tokens=2)["cache_hit"])
        error = chat_service.ProviderError("provider_timeout", retryable=True)
        with patch.object(chat_service, "complete", side_effect=error):
            self.assertEqual(self.chat("bread?", cache_mode="semantic").status_code, 504)
        self.assertFalse(self.ask("bread?")["cache_hit"])

    def openai_down(self):
        """OpenAI fails and Gemini works. Returns the mock, and self.calls records who was asked."""
        real, self.calls = chat_service.complete, []

        async def reply(client, config, model, *rest):
            self.calls.append(model.provider)
            if model.provider == "openai":
                raise chat_service.ProviderError("provider_timeout", retryable=True)
            return await real(client, config, model, *rest)
        return patch.object(chat_service, "complete", side_effect=reply)

    def test_fallback_answers_are_reused_during_an_outage(self):
        with self.openai_down():
            first = self.ask(QUESTION)
            self.assertEqual((first["fallback"], first["cache_hit"]), (True, False))
            self.assertEqual(self.embedder.calls, 1, "one embedding must serve both models")
            for prompt, cache_type in ((QUESTION, "exact"), (REWORDED, "semantic")):
                again = self.ask(prompt)
                self.assertEqual((again["cache_type"], again["fallback"], again["model"], again["provider"]),
                                 (cache_type, True, "gemini/default", "gemini"))
                self.assertEqual(again["choices"], first["choices"])
                self.assertEqual([attempt["status"] for attempt in again["attempts"]], ["provider_timeout"])
            self.assertEqual(self.calls.count("gemini"), 1)

    def test_fallback_answer_belongs_to_the_model_that_wrote_it(self):
        with self.openai_down():
            self.ask(QUESTION)
        self.assertEqual(self.ask(QUESTION, model="gemini/default")["cache_type"], "exact")
        recovered = self.ask(QUESTION)
        self.assertEqual((recovered["model"], recovered["cache_hit"]), ("openai/default", False))

    def test_repeat_after_fallback_and_recovery(self):
        with self.openai_down():
            self.assertEqual(self.ask(QUESTION)["model"], "gemini/default")
        recovered, repeat = self.ask(QUESTION), self.ask(QUESTION)
        self.assertEqual((recovered["model"], recovered["cache_type"]), ("openai/default", None))
        self.assertEqual((repeat["model"], repeat["cache_type"]), ("openai/default", "exact"))

    def test_selected_models_saved_answer_needs_no_provider(self):
        self.ask(QUESTION)
        with self.openai_down():
            saved = self.ask(QUESTION)
        self.assertEqual((saved["model"], saved["cache_type"], self.calls), ("openai/default", "exact", []))

    def test_fallback_reuse_respects_clients_and_the_fallback_option(self):
        other = self.create_key()["api_key"]
        with self.openai_down():
            self.ask(QUESTION)
            self.assertFalse(self.ask(QUESTION, key=other)["cache_hit"])
            refused = self.chat(QUESTION, cache_mode="semantic", allow_fallback=False)
            self.assertEqual(refused.status_code, 504)
            self.assertFalse(self.ask(QUESTION, cache_mode="off")["cache_hit"])

    def test_unusual_text_is_answered(self):
        for prompt in ("null \x00 byte", "👩‍👩‍👧 猫", "a\u2028b", "x" * 8000):
            with self.subTest(prompt[:10]):
                self.ask(prompt)

    def test_clear_removes_only_your_own_answers(self):
        other = self.create_key()["api_key"]
        self.ask(QUESTION)
        self.ask(QUESTION, key=other)
        headers = {"Authorization": f"Bearer {self.key['api_key']}"}
        self.assertEqual(self.client.delete("/v1/cache", headers=headers).json(),
                         {"deleted_exact": 1, "deleted_semantic": 1})
        self.assertFalse(self.ask(REWORDED)["cache_hit"])
        self.assertEqual(self.ask(QUESTION, key=other)["cache_type"], "exact")
        demo = self.client.delete("/v1/cache", headers={"Authorization": f"Bearer {DEMO_KEY}"})
        self.assertEqual(demo.status_code, 403)

    def test_broken_semantic_cache_or_logging_still_answers(self):
        broken = OperationalError("query", {}, Exception("database problem"))
        with self.assertLogs("uvicorn.error"), patch.object(self.app.state.semantic, "nearest", side_effect=broken):
            self.assertFalse(self.ask(QUESTION)["cache_hit"])
        with self.assertLogs("uvicorn.error"), patch.object(chat_service, "write_log", side_effect=broken):
            self.assertEqual(self.ask(QUESTION)["cache_type"], "exact")


class RedisDownTest(GatewayCase):
    options = {"redis_url": "redis://127.0.0.1:1/0", "rate_limit": 3}  # nothing listens on port 1

    def test_gateway_keeps_working_and_limiting(self):
        self.assertEqual(self.client.get("/health").json()["status"], "degraded")
        self.assertEqual(self.chat(QUESTION, cache_mode="semantic").status_code, 200)
        self.assertEqual(self.chat(QUESTION, cache_mode="semantic").json()["cache_type"], "semantic")
        statuses = [self.chat().status_code for _ in range(4)]
        self.assertIn(429, statuses)
        response = self.client.delete("/v1/cache", headers={"Authorization": f"Bearer {self.key['api_key']}"})
        self.assertEqual(response.status_code, 503, "must not claim entries were deleted")


class SafetyChecksTest(unittest.TestCase):
    def test_details_that_change_the_answer(self):
        for first, second in [
            ("What is 15% of 200?", "What is 15% of 300?"),
            ("Why should I use Redis?", "Why should I not use Redis?"),
            ("Why do cats purr?", "Why don't cats purr?"),
            ("Convert Celsius to Fahrenheit", "Convert Fahrenheit to Celsius"),
            ("Is Python faster than Java?", "Is Java faster than Python?"),
            ("Causes of World War I", "Causes of World War II"),
            ("What is 5 + 3?", "What is 5 - 3?"),
            ("What does 猫 mean?", "What does 犬 mean?"),
        ]:
            with self.subTest(first):
                self.assertFalse(same_details(first, second))
                self.assertFalse(same_details(second, first))

    def test_rewording_is_allowed(self):
        self.assertTrue(same_details(QUESTION, REWORDED))
        self.assertTrue(same_details("How does HTTPS work?", "Can you explain how HTTPS works?"))
