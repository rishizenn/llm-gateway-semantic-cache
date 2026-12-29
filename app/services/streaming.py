"""Streaming: send an answer piece by piece, as server-sent events in OpenAI's format."""
import json
import time
from collections.abc import AsyncIterator, Callable

from fastapi.responses import StreamingResponse

from ..llm.base import ProviderError, Result


DONE = "data: [DONE]\n\n"


def event(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


def text_event(request_id: str, model: str, text: str) -> str:
    return event({
        "id": request_id, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    })


def last_event(body: dict) -> str:
    """Ends the answer. "gateway" holds what a normal response reports, such as cache_type and attempts."""
    details = {name: value for name, value in body.items() if name not in {"id", "model", "choices", "usage"}}
    return event({
        "id": body["id"], "object": "chat.completion.chunk", "created": int(time.time()), "model": body["model"],
        "choices": [{"index": 0, "delta": {}, "finish_reason": body["choices"][0]["finish_reason"]}],
        "usage": body["usage"], "gateway": details,
    })


async def replay(body: dict) -> AsyncIterator[str]:
    """A finished answer, such as a cache hit, sent as a stream."""
    yield text_event(body["id"], body["model"], body["choices"][0]["message"]["content"])
    yield last_event(body)
    yield DONE


class LiveAnswer:
    """An answer the provider is still writing. Its first words have already arrived."""

    def __init__(self, first: str | Result, pieces: AsyncIterator[str | Result], record: Callable[[str], None]):
        self.first = first
        self.pieces = pieces
        self.record = record
        self.recorded = False
        self.result: Result | None = None

    async def text(self) -> AsyncIterator[str]:
        """Yields the words, then sets self.result."""
        try:
            piece = self.first
            while not isinstance(piece, Result):
                yield piece
                piece = await anext(self.pieces)
        except ProviderError as error:
            self.finish(error.code)
            raise
        self.result = piece
        self.finish("success")

    def finish(self, status: str):
        if not self.recorded:
            self.recorded = True
            self.record(status)

    async def close(self):
        """Safe to call at any time. Stops the provider if the client has gone."""
        self.finish("cancelled")
        await self.pieces.aclose()


class EventStream(StreamingResponse):
    media_type = "text/event-stream"

    def __init__(self, events: AsyncIterator[str], close: Callable | None, headers: dict):
        # X-Accel-Buffering stops proxies such as nginx from holding the words back.
        super().__init__(events, headers={**headers, "X-Accel-Buffering": "no"})
        self.close = close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Also runs when the client disconnects.
            await self.body_iterator.aclose()
            if self.close:
                await self.close()
