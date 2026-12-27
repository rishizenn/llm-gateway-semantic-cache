"""Adapter for Google Gemini, which has its own request format."""
from ..config import Model
from ..schemas import CompletionRequest, Usage
from .base import ProviderError, Result


def build(model: Model, key: str, request: CompletionRequest) -> tuple[str, dict, dict]:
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
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model.name}:generateContent"
    return url, {"x-goog-api-key": key}, payload


def parse(data: dict) -> Result:
    if data.get("promptFeedback", {}).get("blockReason"):
        raise ProviderError("content_blocked")
    choice = data["candidates"][0]
    reason = choice.get("finishReason", "STOP")
    if reason not in {"STOP", "MAX_TOKENS"}:
        raise ProviderError("content_blocked")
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
