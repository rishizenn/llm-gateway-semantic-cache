"""One adapter for OpenAI, Groq and OpenRouter, which all share the same request format."""
from ..config import PROVIDERS, Model
from ..schemas import CompletionRequest, Usage
from .base import ProviderError, Result


def build(model: Model, key: str, request: CompletionRequest) -> tuple[str, dict, dict]:
    spec = PROVIDERS[model.provider]
    payload = {
        "model": model.name,
        "messages": [message.model_dump() for message in request.messages],
        spec.limit_field: request.max_tokens,
    }
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    return f"{spec.base_url}/chat/completions", {"Authorization": f"Bearer {key}"}, payload


def parse(data: dict) -> Result:
    choice = data["choices"][0]
    message = choice["message"]
    reason = choice["finish_reason"]
    if message.get("refusal") or reason == "content_filter":
        raise ProviderError("content_blocked")
    if reason == "error":
        raise ValueError("The provider failed partway through the answer")
    usage = data.get("usage")
    return Result(
        message["content"] or "",
        Usage.model_validate(usage) if usage else None,
        "length" if reason == "length" else "stop",
    )
