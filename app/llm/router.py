"""Chooses which providers to try, and sends one request to one provider."""
import asyncio
import json
import time
from collections.abc import AsyncIterator

import httpx

from ..config import PROVIDERS, Model, Settings
from ..schemas import CompletionRequest
from . import gemini, mock, openai_compatible
from .base import ProviderError, Result


MAX_PROVIDERS = 3


def plan_routes(settings: Settings, selected: Model, allow_fallback: bool) -> list[Model]:
    """The requested model first, then other providers. Real fallback never picks a paid provider."""
    routes = [selected]
    if allow_fallback:
        routes.extend(
            model for model in settings.models.values()
            if model.provider != selected.provider
            and (settings.mode == "mock" or not PROVIDERS[model.provider].paid)
        )
    return routes[:MAX_PROVIDERS]


def check_status(response: httpx.Response):
    status = response.status_code
    if status in {402, 429}:  # 402: the provider wants payment, so its free quota can't be used.
        raise ProviderError("provider_rate_limited", retryable=True)
    if status in {408, 504}:
        raise ProviderError("provider_timeout", retryable=True)
    if 500 <= status < 600:
        raise ProviderError("provider_unavailable", retryable=True)
    if status in {401, 403, 404}:
        raise ProviderError("provider_configuration_error")
    if not response.is_success:
        raise ProviderError("provider_rejected_request")


async def complete(
    client: httpx.AsyncClient, settings: Settings, model: Model,
    request: CompletionRequest, primary: bool, timeout: float | None = None,
) -> Result:
    if settings.mode == "mock":
        return await mock.complete(model, request, primary)

    adapter = gemini if model.provider == "gemini" else openai_compatible
    url, headers, payload = adapter.build(model, settings.provider_keys[model.provider], request)
    limit = settings.timeout if timeout is None else timeout
    try:
        async with asyncio.timeout(limit):
            response = await client.post(url, headers=headers, json=payload)
    except (TimeoutError, httpx.TimeoutException):
        raise ProviderError("provider_timeout", retryable=True) from None
    except httpx.RequestError:
        raise ProviderError("provider_unavailable", retryable=True) from None

    check_status(response)
    try:
        result = adapter.parse(response.json())
        if not isinstance(result.text, str):
            raise ValueError("Invalid completion text")
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        raise ProviderError("provider_invalid_response", retryable=True) from None


async def read_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Splits only at newlines. httpx's aiter_lines also splits at rarer characters that can be part of an answer."""
    waiting = b""
    async for data in response.aiter_bytes():
        *lines, waiting = (waiting + data).split(b"\n")
        for line in lines:
            yield line.decode()
    if waiting:
        yield waiting.decode()


async def stream(
    client: httpx.AsyncClient, settings: Settings, model: Model,
    request: CompletionRequest, primary: bool, timeout: float,
) -> AsyncIterator[str | Result]:
    """Yields words as they arrive, then one Result with the whole answer.

    timeout covers the wait for the first words. After that, it is the longest allowed silence.
    """
    if settings.mode == "mock":
        async for piece in mock.stream(model, request, primary):
            yield piece
        return

    adapter = gemini if model.provider == "gemini" else openai_compatible
    url, headers, payload = adapter.build(model, settings.provider_keys[model.provider], request, stream=True)
    texts, usage, finish_reason, response = [], None, None, None
    give_up_at = time.perf_counter() + timeout
    try:
        async with asyncio.timeout(timeout):
            response = await client.send(client.build_request("POST", url, headers=headers, json=payload), stream=True)
        check_status(response)
        lines = read_lines(response)
        while True:
            limit = settings.timeout if texts else give_up_at - time.perf_counter()
            async with asyncio.timeout(limit):
                line = await anext(lines, None)
            if line is None:
                break
            if not line.startswith("data:"):
                continue  # Blank lines and comments keep the connection alive.
            data = line[5:].strip()
            if data == "[DONE]":
                break
            piece = adapter.parse_piece(json.loads(data))
            usage, finish_reason = piece.usage or usage, piece.finish_reason or finish_reason
            if piece.text:
                texts.append(piece.text)
                yield piece.text
        if finish_reason is None:
            raise ValueError("The answer stopped before it was finished")
        yield Result("".join(texts), usage, finish_reason)
    except (TimeoutError, httpx.TimeoutException):
        raise ProviderError("provider_timeout", retryable=True) from None
    except httpx.RequestError:
        raise ProviderError("provider_unavailable", retryable=True) from None
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        raise ProviderError("provider_invalid_response", retryable=True) from None
    finally:
        if response is not None:
            await response.aclose()  # Tells the provider to stop writing.
