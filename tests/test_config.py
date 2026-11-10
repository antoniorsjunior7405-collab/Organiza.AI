import os
import unittest
from unittest.mock import patch

from organiza_ai.config import get_ai_provider, get_api_key, get_base_url, get_model


class ProviderConfigTests(unittest.TestCase):
    def test_defaults_to_free_local_ollama(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_ai_provider(), "ollama")
            self.assertEqual(get_api_key(), "ollama")
            self.assertEqual(get_model(), "llama3.2")
            self.assertEqual(get_base_url(), "http://localhost:11434/v1")

    def test_openai_requires_key_and_uses_cloud_default(self):
        with patch.dict(os.environ, {"AI_PROVIDER": "openai"}, clear=True):
            self.assertEqual(get_ai_provider(), "openai")
            self.assertIsNone(get_api_key())
            self.assertEqual(get_model(), "gpt-4o-mini")
            self.assertIsNone(get_base_url())

    def test_openai_custom_key_and_model(self):
        with patch.dict(
            os.environ,
            {
                "AI_PROVIDER": "openai",
                "OPENAI_API_KEY": "test-key",
                "AI_MODEL": "custom-model",
            },
            clear=True,
        ):
            self.assertEqual(get_api_key(), "test-key")
            self.assertEqual(get_model(), "custom-model")

    def test_unknown_provider_is_rejected(self):
        with patch.dict(os.environ, {"AI_PROVIDER": "unknown"}, clear=True):
            with self.assertRaises(ValueError):
                get_ai_provider()


if __name__ == "__main__":
    unittest.main()
