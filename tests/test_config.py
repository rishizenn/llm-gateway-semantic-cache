import os
import unittest
from unittest.mock import patch

from app.config import check_model_name, load_models


class ConfigTest(unittest.TestCase):
    def test_model_names(self):
        check_model_name("groq", "openai/gpt-oss-20b")
        check_model_name("openrouter", "google/gemma-4-31b-it:free")
        with self.assertRaisesRegex(ValueError, ":free"):
            check_model_name("openrouter", "google/gemma-4-31b-it")
        with self.assertRaises(ValueError):
            check_model_name("gemini", "../other:path")

    def test_live_mode_only_offers_providers_with_a_key(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "stub"}, clear=True):
            models, _ = load_models("live")
        self.assertEqual(list(models), ["groq/default"])
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            load_models("live")
