"""Shapes shared by every provider."""
from dataclasses import dataclass
from decimal import Decimal

from ..config import Model
from ..schemas import Usage


class ProviderError(Exception):
    """retryable=True means another provider might succeed."""

    def __init__(self, code: str, retryable: bool = False, retry_after: int | None = None):
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass(frozen=True)
class Result:
    """A whole answer. When streaming, also one piece of it: finish_reason is None until the last one."""
    text: str
    usage: Usage | None
    finish_reason: str | None


def estimate(model: Model, usage: Usage | None) -> Decimal | None:
    if usage is None or model.input_price is None or model.output_price is None:
        return None
    return (
        (usage.prompt_tokens * model.input_price + usage.completion_tokens * model.output_price)
        / Decimal(1_000_000)
    ).quantize(Decimal("0.000000000001"))
