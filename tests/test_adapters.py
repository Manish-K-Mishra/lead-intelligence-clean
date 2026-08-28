import unittest

from lead_intelligence.llm.adapters import OllamaAdapter, OpenAICompatibleAdapter


class AdapterShapeTests(unittest.TestCase):
    def test_ollama_payload_uses_chat_api(self):
        adapter = OllamaAdapter(model="gemma4:e2b")
        payload = adapter._payload("hello")
        self.assertEqual(payload["model"], "gemma4:e2b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["format"], "json")
        self.assertEqual(adapter._extract_text({"message": {"content": "READY"}}), "READY")

    def test_openai_adapter_only_overrides_provider_shape(self):
        adapter = OpenAICompatibleAdapter(api_key="test")
        self.assertIn("Authorization", adapter._headers())
        self.assertEqual(adapter._extract_text({"choices": [{"message": {"content": "READY"}}]}), "READY")


if __name__ == "__main__":
    unittest.main()
