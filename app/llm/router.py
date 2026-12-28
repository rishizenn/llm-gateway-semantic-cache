"""Chooses which providers to try, and sends one request to one provider."""
import asyncio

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
    try:
        result = adapter.parse(response.json())
        if not isinstance(result.text, str):
            raise ValueError("Invalid completion text")
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        raise ProviderError("provider_invalid_response", retryable=True) from None
