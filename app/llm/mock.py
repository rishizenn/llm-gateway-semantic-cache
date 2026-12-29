"""A fake provider: free, offline, and able to fail on request."""
import asyncio
import math
import re
from collections.abc import AsyncIterator

from ..config import Model
from ..schemas import CompletionRequest, Usage
from .base import ProviderError, Result


DELAYS = {"openai": 0.12, "gemini": 0.19, "groq": 0.08, "openrouter": 0.25}
WORD_DELAY = 0.02
FAILURES = {
    "timeout": "provider_timeout",
    "rate_limit": "provider_rate_limited",
    "unavailable": "provider_unavailable",
    "bad_request": "provider_rejected_request",
}


async def complete(model: Model, request: CompletionRequest, primary: bool) -> Result:
    await asyncio.sleep(DELAYS[model.provider])
    if request.simulate == "outage":
        raise ProviderError("provider_unavailable", retryable=True)
    if primary and request.simulate:
        raise ProviderError(FAILURES[request.simulate], retryable=request.simulate != "bad_request")
    prompt_tokens = math.ceil(sum(len(message.content) for message in request.messages) / 4)
    words = (
        f"Mock response from {model.provider.title()}. The gateway routed your request successfully. "
        f"Your latest message: {request.messages[-1].content}"
    ).split()
    output = " ".join(words[:request.max_tokens])
    completion_tokens = min(request.max_tokens, math.ceil(len(output) / 4))
    return Result(
        output,
        Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
              total_tokens=prompt_tokens + completion_tokens),
        "length" if len(words) > request.max_tokens else "stop",
    )


async def stream(model: Model, request: CompletionRequest, primary: bool) -> AsyncIterator[str | Result]:
    result = await complete(model, request, primary)
    for word in re.findall(r"\S+\s*", result.text):
        yield word
        await asyncio.sleep(WORD_DELAY)
    yield result
