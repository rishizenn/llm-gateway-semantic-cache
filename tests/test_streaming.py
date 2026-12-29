import asyncio
import json
import threading
import time
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import httpx
import uvicorn

from app.config import Model
from tests.helpers import GatewayCase, bearer


QUESTION = "What is database indexing?"
GEMINI = [{"candidates": [{"content": {"parts": [{"text": "Hello "}]}}]},
          {"candidates": [{"content": {"parts": [{"text": "there"}]}, "finishReason": "STOP"}],
           "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7}}]
GROQ = [{"choices": [{"delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "Groq "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "text"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}]


def parse(response):
    """Returns (text, last event, whether the stream ended with [DONE])."""
    lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    events = [json.loads(line) for line in lines if line != "[DONE]"]
    text = "".join(event["choices"][0]["delta"].get("content", "") for event in events if "choices" in event)
    return text, events[-1], lines[-1] == "[DONE]"


class ProviderStream(httpx.AsyncByteStream):
    """A provider's stream. An item can be data, an exception to raise, or "hang"."""

    def __init__(self, items):
        self.items = items
        self.closed = False

    async def __aiter__(self):
        for item in self.items:
            if item == "hang":
                await asyncio.sleep(60)
            elif isinstance(item, Exception):
                raise item
            else:
                data = f"data: {json.dumps(item, ensure_ascii=False)}\r\n\r\n".encode()
                yield data[:20]  # Networks can split the data anywhere, even inside a character.
                yield data[20:]

    async def aclose(self):
        self.closed = True


@patch("app.services.chat_service.RETRY_WAIT", (0, 0))
class LiveStreamTest(GatewayCase):
    options = {
        "mode": "live", "demo": False, "timeout": 1, "provider_keys": {"gemini": "stub", "groq": "stub"},
        "models": {f"{name}/default": Model(f"{name}/default", name, name, None, None) for name in ("gemini", "groq")},
    }

    def setUp(self):
        super().setUp()
        self.gemini, self.groq, self.sent = GEMINI, GROQ, []
        self.app.state.chat.client = httpx.AsyncClient(transport=httpx.MockTransport(self.reply))
        self.breaker = self.app.state.chat.breakers["gemini"]

    def reply(self, request):
        gemini = request.url.host == "generativelanguage.googleapis.com"
        items = self.gemini if gemini else self.groq
        self.sent.append((str(request.url), json.loads(request.content)))
        if isinstance(items, int):
            return httpx.Response(items)
        self.provider = ProviderStream(items)
        return httpx.Response(200, stream=self.provider)

    def ask(self, model="gemini/default", **options):
        return self.chat(QUESTION, model=model, stream=True, **options)

    def test_both_provider_formats(self):
        response = self.ask()
        self.assertTrue(response.headers["Content-Type"].startswith("text/event-stream"))
        self.assertEqual((response.headers["Cache-Control"], response.headers["X-Frame-Options"]), ("no-store", "DENY"))
        text, last, done = parse(response)
        self.assertEqual((text, done, last["usage"]["total_tokens"]), ("Hello there", True, 7))
        self.assertEqual((last["model"], last["choices"][0]["finish_reason"]), ("gemini/default", "stop"))
        self.assertTrue(self.sent[0][0].endswith(":streamGenerateContent?alt=sse"))

        text, last, done = parse(self.ask("groq/default"))
        self.assertEqual((text, done, last["usage"]["total_tokens"]), ("Groq text", True, 6))
        self.assertTrue(self.sent[1][1]["stream"])
        self.assertTrue(self.provider.closed)

    def test_fallback_before_the_first_words(self):
        for failure in (500, 429, ["hang"], [], [httpx.ReadError("broken")]):
            with self.subTest(failure):
                self.breaker.change("closed")
                self.gemini = failure
                text, last, done = parse(self.ask())
                self.assertEqual((text, done, last["model"]), ("Groq text", True, "groq/default"))
                self.assertTrue(last["gateway"]["fallback"])

    def test_no_fallback_after_the_first_words(self):
        for failure, code in ((httpx.ReadError("broken"), "provider_unavailable"), ("hang", "provider_timeout")):
            with self.subTest(code):
                self.sent.clear()
                self.gemini = [GEMINI[0], failure]
                text, last, done = parse(self.ask(cache_mode="semantic"))
                self.assertEqual((text, last["error"], done), ("Hello ", code, False))
                self.assertEqual(len(self.sent), 1)
                self.assertEqual(self.get("/v1/usage")["recent"][0]["status"], code)
        self.assertEqual(self.breaker.failures, 2)
        self.gemini = GEMINI
        self.assertFalse(parse(self.ask(cache_mode="semantic"))[1]["gateway"]["cache_hit"], "half answers are not saved")

    def test_answer_cut_off_without_an_ending_is_an_error(self):
        self.gemini = GEMINI[:1]
        self.assertEqual(parse(self.ask())[1]["error"], "provider_invalid_response")

    def test_unusual_characters_survive(self):
        text = "a\u2028b\x85c\n\n猫 👩‍👧"
        self.gemini = [{"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}]
        lines = self.ask().text.split("\n")
        self.assertEqual(json.loads(lines[0][6:])["choices"][0]["delta"]["content"], text)

    def test_answer_too_similar_to_existing_text(self):
        stopped = {"candidates": [{"finishReason": "RECITATION"}]}
        with self.assertLogs("uvicorn.error", "WARNING") as logs:
            self.gemini = [stopped]
            self.assertEqual(parse(self.ask())[0], "Groq text")
            self.gemini = [GEMINI[0], stopped]
            text, last, _ = parse(self.ask())
        self.assertEqual((text, last["error"]), ("Hello ", "answer_too_similar"))
        self.assertIn("RECITATION", logs.output[0])
        self.assertEqual(self.breaker.failures, 0)

    def test_safety_block_never_falls_back(self):
        self.gemini = [{"candidates": [{"finishReason": "SAFETY"}]}]
        with self.assertLogs("uvicorn.error", "WARNING"):
            response = self.ask()
        self.assertEqual((response.status_code, response.json()["error"], len(self.sent)), (422, "content_blocked", 1))

    def test_errors_before_the_stream_are_normal_responses(self):
        self.gemini = 500
        response = self.ask(allow_fallback=False)
        self.assertEqual((response.status_code, response.json()["error"]), (503, "provider_unavailable"))

    def test_streams_and_normal_requests_share_the_cache(self):
        first = parse(self.ask(cache_mode="semantic"))
        text, last, done = parse(self.ask(cache_mode="semantic"))
        self.assertEqual((text, last["gateway"]["cache_type"], done), (first[0], "exact", True))
        self.assertEqual(self.chat(QUESTION, model="gemini/default", cache_mode="semantic").json()["cache_type"], "exact")
        reworded = self.chat("Explain indexing in a database", model="gemini/default", stream=True, cache_mode="semantic")
        self.assertEqual(parse(reworded)[1]["gateway"]["cache_type"], "semantic")
        self.assertEqual(len(self.sent), 1)

    def test_client_disconnect_stops_the_provider(self):
        self.gemini = [GEMINI[0], "hang"]
        self.app.state.chat.settings = self.settings.__class__(**{**self.settings.__dict__, "timeout": 30})
        # The test client can't disconnect early, so serve the same app on a real port.
        server = uvicorn.Server(uvicorn.Config(self.app, port=0, log_level="error", lifespan="off"))
        chat = self.app.state.chat

        async def serve():
            chat.client = httpx.AsyncClient(transport=httpx.MockTransport(self.reply))
            await server.serve()
        with patch.object(server, "capture_signals", return_value=nullcontext()):
            thread = threading.Thread(target=self.client.portal.call, args=(serve,))
            thread.start()
            try:
                self.wait_for(lambda: server.started)
                port = server.servers[0].sockets[0].getsockname()[1]
                with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                                  headers=bearer(self.key["api_key"]), json={
                                      "model": "gemini/default", "stream": True,
                                      "messages": [{"role": "user", "content": QUESTION}]}) as response:
                    self.assertIn("Hello", next(response.iter_lines()))
                    self.assertFalse(self.provider.closed)
                self.wait_for(lambda: self.provider.closed)
                self.wait_for(lambda: self.get("/v1/usage")["requests"] == 1)
            finally:
                server.should_exit = True
                thread.join(10)
        self.assertEqual(self.get("/v1/usage")["recent"][0]["status"], "client_disconnected")
        self.assertEqual((self.breaker.status, self.breaker.failures), ("ok", 0))

    def wait_for(self, condition):
        end = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), end, "took too long")
            time.sleep(0.02)


class MockStreamTest(GatewayCase):
    def test_mock_mode_streams_word_by_word(self):
        response = self.chat(stream=True)
        text, last, done = parse(response)
        self.assertGreater(response.text.count("data: "), 5)
        self.assertEqual(text, self.chat().json()["choices"][0]["message"]["content"])
        self.assertEqual((done, last["gateway"]["mode"]), (True, "mock"))


if __name__ == "__main__":
    unittest.main()
