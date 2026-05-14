import json
import unittest
from unittest.mock import patch

from langchain_core.runnables import Runnable

from studio.config import ModelProviderConfig, StudioConfig
from studio.llms import ModelRouter
from studio.llms.providers import DeepSeekDraftProvider
from studio.models import RetrievedChunk


class FakeMessage:
    def __init__(self, content: str):
        self.content = content


class FakeChatModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeMessage(response)


class DeepSeekProviderTests(unittest.TestCase):
    def test_deepseek_provider_parses_structured_article_and_citations(self):
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="Milvus stores vectors.",
            score=0.9,
            metadata={"source": "note.md"},
            source="note.md",
        )
        chat = FakeChatModel(
            [
                json.dumps(
                    {
                        "article": "# Title\n\nMilvus stores vectors. [C1]",
                        "citations": [
                            {
                                "citation_id": "C1",
                                "chunk_id": "c1",
                                "claim": "Milvus stores vectors.",
                                "source": "note.md",
                                "evidence_text": "Milvus stores vectors.",
                            }
                        ],
                    }
                )
            ]
        )
        provider = DeepSeekDraftProvider(chat_model=chat, model_name="deepseek-chat", max_retries=2)

        article, citations = provider.invoke({"topic": "Milvus", "chunks": [chunk]})

        self.assertIsInstance(provider, Runnable)
        self.assertIn("Milvus stores vectors", article)
        self.assertEqual(citations[0].chunk_id, "c1")
        self.assertEqual(provider.last_call.provider, "deepseek")
        self.assertEqual(provider.last_call.model, "deepseek-chat")
        self.assertFalse(provider.last_call.fallback_used)
        self.assertNotIn("api", str(provider.last_call).lower())

    def test_deepseek_provider_retries_then_falls_back_to_local(self):
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="Fallback content.",
            score=0.9,
            metadata={"source": "note.md"},
            source="note.md",
        )
        chat = FakeChatModel(["not json", "still not json", "bad again"])
        provider = DeepSeekDraftProvider(chat_model=chat, model_name="deepseek-chat", max_retries=2)

        article, citations = provider.invoke({"topic": "Fallback", "chunks": [chunk]})

        self.assertIn("# Fallback", article)
        self.assertEqual(citations[0].chunk_id, "c1")
        self.assertEqual(len(chat.calls), 3)
        self.assertTrue(provider.last_call.fallback_used)
        self.assertEqual(provider.last_call.retry_count, 2)
        self.assertIn("parse", provider.last_call.error_summary.lower())

    def test_model_router_uses_deepseek_when_configured(self):
        config = StudioConfig(
            root_dir=".",
            index_dir="data/indexes",
            model_provider="deepseek",
            deepseek_model_name="deepseek-chat",
            model_max_retries=2,
            model_providers={
                "deepseek": ModelProviderConfig(
                    base_url="https://deepseek.example/v1",
                    api_key="secret",
                )
            },
        )

        with patch("studio.llms.router.DeepSeekDraftProvider") as provider_cls:
            provider = provider_cls.return_value
            provider.invoke.return_value = ("article", [])
            router = ModelRouter(config)
            result = router.invoke({"topic": "x", "chunks": []})

        self.assertEqual(result, ("article", []))
        provider_cls.assert_called_once()
        _, kwargs = provider_cls.call_args
        self.assertEqual(kwargs["model_name"], "deepseek-chat")
        self.assertEqual(kwargs["base_url"], "https://deepseek.example/v1")
        self.assertEqual(kwargs["api_key"], "secret")

    def test_model_router_keeps_local_default(self):
        router = ModelRouter()
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="Local generation stays deterministic.",
            score=1.0,
            metadata={"source": "note.md"},
            source="note.md",
        )

        article, citations = router.invoke({"topic": "Local", "chunks": [chunk]})

        self.assertIn("# Local", article)
        self.assertEqual(citations[0].chunk_id, "c1")

    def test_model_router_requires_deepseek_api_key_when_opted_in(self):
        config = StudioConfig(
            root_dir=".",
            index_dir="data/indexes",
            model_provider="deepseek",
            deepseek_model_name="deepseek-chat",
            model_providers={"deepseek": ModelProviderConfig(base_url="https://example.test", api_key=None)},
        )

        with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
            ModelRouter(config)


if __name__ == "__main__":
    unittest.main()
