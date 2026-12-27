import os
import unittest
from decimal import Decimal
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from app.config import EMBEDDING_SIZE, Model, Settings
from app.main import create_app


ADMIN = "admin-only-test-credential-for-gateway"


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def settings(database_url="sqlite://", redis_url="", **options):
    return Settings(**{
        "mode": "mock", "demo": True, "admin_token": ADMIN, "database_url": database_url,
        "redis_url": redis_url, "rate_limit": 30, "timeout": 2, "cache_ttl": 60,
        "models": {
            "openai/default": Model("openai/default", "openai", "mock-openai", Decimal("0.4"), Decimal("1.6")),
            "gemini/default": Model("gemini/default", "gemini", "mock-gemini", Decimal("0.3"), Decimal("2.5")),
        },
        "provider_keys": {}, "similarity_threshold": 0.9, **options,
    })


class FakeEmbedder:
    """Fast and predictable: questions about the same topic word point the same way."""
    status = "ready"
    topics = ["index", "bread", "mode"]

    def __init__(self):
        self.calls = 0

    def embed(self, text):
        self.calls += 1
        vector = [0.0] * EMBEDDING_SIZE
        for position, topic in enumerate(self.topics):
            if topic in text.lower():
                vector[position] = 1.0
        vector[-1] = 0.1
        return vector


class GatewayCase(unittest.TestCase):
    options = {}

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True))
        self.settings = settings(
            os.getenv("TEST_DATABASE_URL") or f"sqlite:///{directory}/test.db",
            **{"redis_url": os.getenv("TEST_REDIS_URL", ""), **self.options},
        )
        self.embedder = FakeEmbedder()
        self.app = create_app(self.settings, self.embedder)
        self.client = self.enterContext(TestClient(self.app))
        self.key = self.create_key()

    def create_key(self):
        response = self.client.post("/v1/keys", headers=bearer(ADMIN), json={"name": "Test client"})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def chat(self, prompt="Hello", key=None, **options):
        return self.client.post("/v1/chat/completions", headers=bearer(key or self.key["api_key"]), json={
            "model": "openai/default", "messages": [{"role": "user", "content": prompt}], **options,
        })

    def get(self, path, key=None):
        return self.client.get(path, headers=bearer(key or self.key["api_key"])).json()
