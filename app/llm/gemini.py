"""Adapter for Google Gemini, which has its own request format."""
import logging
from dataclasses import replace

from ..config import Model
from ..schemas import CompletionRequest, Usage
from .base import ProviderError, Result


log = logging.getLogger("uvicorn.error")


def build(model: Model, key: str, request: CompletionRequest, stream: bool = False) -> tuple[str, dict, dict]:
    config = {"maxOutputTokens": request.max_tokens}
    if request.temperature is not None:
        config["temperature"] = request.temperature
    payload = {
        "contents": [
            {"role": "model" if message.role == "assistant" else "user", "parts": [{"text": message.content}]}
            for message in request.messages if message.role != "system"
        ],
        "generationConfig": config,
    }
    instructions = [{"text": message.content} for message in request.messages if message.role == "system"]
    if instructions:
        payload["systemInstruction"] = {"parts": instructions}
    action = "streamGenerateContent?alt=sse" if stream else "generateContent"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model.name}:{action}"
    return url, {"x-goog-api-key": key}, payload


def stopped(reason: str) -> ProviderError:
    log.warning("Gemini stopped early. Reason: %.40r", reason)
    if reason == "RECITATION":  # Its answer came too close to existing text. Another model may word it differently.
        return ProviderError("answer_too_similar", retryable=True)
    return ProviderError("content_blocked")  # Not retryable: fallback must not get around a safety block.


def parse(data: dict) -> Result:
    blocked = data.get("promptFeedback", {}).get("blockReason")
    if blocked:
        raise stopped(blocked)
    choice = data["candidates"][0]
    reason = choice.get("finishReason", "STOP")
    if reason not in {"STOP", "MAX_TOKENS"}:
        raise stopped(reason)
    text = "".join(
        part.get("text", "") for part in choice.get("content", {}).get("parts", [])
        if not part.get("thought")
    )
    metadata = data.get("usageMetadata")
    usage = None
    if metadata and "promptTokenCount" in metadata and "totalTokenCount" in metadata:
        usage = Usage(
            prompt_tokens=metadata["promptTokenCount"],
            completion_tokens=metadata.get("candidatesTokenCount", 0) + metadata.get("thoughtsTokenCount", 0),
            total_tokens=metadata["totalTokenCount"],
        )
    return Result(text, usage, "length" if reason == "MAX_TOKENS" else "stop")


def parse_piece(data: dict) -> Result:
    """Each piece looks like a whole answer, but only the last one has a finishReason."""
    if data.get("error"):
        raise ValueError("The provider failed partway through the answer")
    if not data.get("candidates") and not data.get("promptFeedback", {}).get("blockReason"):
        data = {**data, "candidates": [{}]}  # Only token counts.
    piece = parse(data)
    return piece if data["candidates"][0].get("finishReason") else replace(piece, finish_reason=None)
