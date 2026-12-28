"""Reads settings from environment variables / .env and checks them at startup."""
import os
import re
from dataclasses import dataclass
from decimal import Decimal

from dotenv import load_dotenv


DEMO_KEY = "llmg_local_demo_public_mock_only"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_SIZE = 384


@dataclass(frozen=True)
class Provider:
    """What differs between providers. All but Gemini speak OpenAI's request format."""
    default_model: str
    mock_prices: tuple[str, str]
    base_url: str = ""
    limit_field: str = "max_tokens"
    paid: bool = False


# Order matters: it is the order in which fallback tries providers.
PROVIDERS = {
    "gemini": Provider("gemini-3.5-flash-lite", ("0.30", "2.50")),
    "groq": Provider("openai/gpt-oss-20b", ("0.10", "0.50"),
                     "https://api.groq.com/openai/v1", "max_completion_tokens"),
    "openrouter": Provider("google/gemma-4-31b-it:free", ("0.15", "0.60"), "https://openrouter.ai/api/v1"),
    "openai": Provider("gpt-4.1-mini", ("0.40", "1.60"),
                       "https://api.openai.com/v1", "max_completion_tokens", paid=True),
}


@dataclass(frozen=True)
class Model:
    alias: str
    provider: str
    name: str
    input_price: Decimal | None
    output_price: Decimal | None


@dataclass(frozen=True)
class Settings:
    mode: str
    demo: bool
    admin_token: str
    database_url: str
    redis_url: str
    rate_limit: int
    timeout: int
    cache_ttl: int
    models: dict[str, Model]
    provider_keys: dict[str, str]
    deadline: int = 40
    semantic_enabled: bool = True
    similarity_threshold: float = 0.90
    embedding_cache_dir: str = ""
    breaker_failures: int = 5
    breaker_skip_seconds: int = 10


def boolean(name: str, default: str) -> bool:
    value = os.getenv(name, default).lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name} must be true or false")
    return value in {"true", "1"}


def number(name: str, default: str, minimum: float, maximum: float, kind=int):
    value = kind(os.getenv(name, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def price(name: str) -> Decimal | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    amount = Decimal(value)
    if not amount.is_finite() or not 0 <= amount <= 100_000:
        raise ValueError(f"{name} must be a finite amount between 0 and 100000")
    return amount


def check_model_name(provider: str, name: str) -> None:
    # Gemini's model name becomes part of the URL, so "/" and ":" stay forbidden there.
    pattern = r"[a-zA-Z0-9_.-]{1,100}" if provider == "gemini" else r"[a-zA-Z0-9_.:/-]{1,100}"
    if not re.fullmatch(pattern, name):
        raise ValueError(f"Invalid {provider.upper()}_MODEL")
    if provider == "openrouter" and not name.endswith(":free"):
        raise ValueError("OPENROUTER_MODEL must end in :free so it can never cost money")


def load_models(mode: str) -> tuple[dict[str, Model], dict[str, str]]:
    keys, models = {}, {}
    for provider, spec in PROVIDERS.items():
        prefix = provider.upper()
        keys[provider] = os.getenv(f"{prefix}_API_KEY", "").strip()
        if mode == "live" and not keys[provider]:
            continue
        name = os.getenv(f"{prefix}_MODEL", "").strip() or spec.default_model
        check_model_name(provider, name)
        if mode == "mock":
            name = f"mock-{provider}"
            input_price, output_price = map(Decimal, spec.mock_prices)
        else:
            input_price = price(f"{prefix}_INPUT_USD_PER_MILLION")
            output_price = price(f"{prefix}_OUTPUT_USD_PER_MILLION")
            if (input_price is None) != (output_price is None):
                raise ValueError(f"Configure both {prefix} prices together")
        alias = f"{provider}/default"
        models[alias] = Model(alias, provider, name, input_price, output_price)
    if not models:
        raise ValueError("Live mode requires at least one provider API key")
    return models, keys


def load_settings() -> Settings:
    # .env wins over values left behind in the terminal. Docker has no .env file inside the
    # container, so there the values from compose.yaml are used.
    load_dotenv(override=True)
    mode = os.getenv("GATEWAY_MODE", "mock")
    if mode not in {"mock", "live"}:
        raise ValueError("GATEWAY_MODE must be mock or live")
    demo = boolean("GATEWAY_DEMO", "true" if mode == "mock" else "false")
    if demo and mode != "mock":
        raise ValueError("GATEWAY_DEMO requires mock mode")
    admin_token = os.getenv("GATEWAY_ADMIN_TOKEN", "").strip()
    if (admin_token or mode == "live") and (
        len(admin_token) < 32 or admin_token == DEMO_KEY or not admin_token.isascii()
        or any(character.isspace() for character in admin_token)
    ):
        raise ValueError("Set GATEWAY_ADMIN_TOKEN to a private token of at least 32 characters")
    models, keys = load_models(mode)
    return Settings(
        mode=mode,
        demo=demo,
        admin_token=admin_token,
        database_url=os.getenv("DATABASE_URL", "sqlite:///./semantic_gateway.db"),
        redis_url=os.getenv("REDIS_URL", ""),
        rate_limit=number("RATE_LIMIT_PER_MINUTE", "30", 1, 10000),
        timeout=number("REQUEST_TIMEOUT_SECONDS", "20", 1, 120),
        cache_ttl=number("CACHE_TTL_SECONDS", "3600", 0, 86400),
        models=models,
        provider_keys=keys,
        deadline=number("REQUEST_DEADLINE_SECONDS", "40", 1, 300),
        semantic_enabled=boolean("SEMANTIC_CACHE_ENABLED", "true"),
        similarity_threshold=number("SIMILARITY_THRESHOLD", "0.90", 0, 1, float),
        embedding_cache_dir=os.getenv("EMBEDDING_CACHE_DIR", "").strip(),
        breaker_failures=number("BREAKER_FAILURES", "5", 1, 100),
        breaker_skip_seconds=number("BREAKER_SKIP_SECONDS", "10", 1, 600),
    )
