"""Decides when two requests count as "the same"."""
import hashlib
import json

from ..config import EMBEDDING_MODEL, Model
from ..schemas import CompletionRequest


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def fingerprint(*parts) -> str:
    return digest(json.dumps(parts, sort_keys=True))


def exact_key(client_id: str, mode: str, model: Model, body: CompletionRequest) -> str:
    """Everything that can change the answer, and nothing that can't (such as allow_fallback).

    client_id stays readable at the front so one client's entries can be found and cleared.
    """
    messages = [message.model_dump() for message in body.messages]
    return f"{client_id}:" + fingerprint(
        mode, model.provider, model.name, messages, body.temperature, body.max_tokens)


def config_hash(mode: str, model: Model, body: CompletionRequest) -> str:
    """Like exact_key, but without the question: that is compared by meaning instead."""
    system = [message.content for message in body.messages if message.role == "system"]
    return fingerprint(mode, model.provider, model.name, system, body.temperature, body.max_tokens, EMBEDDING_MODEL)
