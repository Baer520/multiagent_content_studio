import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import ModelProviderConfig, StudioConfig
from studio.studio import ContentStudio


class FakeMessage:
    def __init__(self, content: str):
        self.content = content


class FakeChatModel:
    def __init__(self, response: str):
        self.response = response
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return FakeMessage(self.response)


class Phase4CWriterProviderWorkflowTests(unittest.TestCase):
    def test_create_status_and_export_persist_qwen_and_doubao_model_summaries(self):
        for provider_name, model_name in (("qwen", "qwen-plus"), ("doubao", "doubao-lite")):
            with self.subTest(provider=provider_name):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    docs = root / "docs"
                    docs.mkdir()
                    (docs / "note.md").write_text(
                        "# Domestic Providers\n\nDomestic providers write grounded drafts.",
                        encoding="utf-8",
                    )
                    response = json.dumps(
                        {
                            "article": "# Domestic Providers\n\nDomestic providers write grounded drafts. [C1]",
                            "citations": [
                                {
                                    "citation_id": "C1",
                                    "chunk_id": "note_0_0",
                                    "claim": "Domestic providers write grounded drafts.",
                                    "source": (docs / "note.md").as_posix(),
                                    "evidence_text": "Domestic providers write grounded drafts.",
                                }
                            ],
                        }
                    )
                    config = StudioConfig(
                        root_dir=root,
                        index_dir=root / "indexes",
                        runs_dir=root / "runs",
                        vector_store_backend="local",
                        model_provider=provider_name,
                        qwen_model_name="qwen-plus",
                        doubao_model_name="doubao-lite",
                        model_providers={
                            provider_name: ModelProviderConfig(
                                base_url=f"https://{provider_name}.example/v1",
                                api_key="secret",
                            )
                        },
                    )
                    studio = ContentStudio(config)
                    studio.ingest_documents(docs, "notes")

                    with patch("langchain_openai.ChatOpenAI", return_value=FakeChatModel(response)):
                        result = studio.create_article("Domestic Providers", "notes")

                    status = studio.get_status(str(result.task_id))
                    exported = studio.export_article(str(result.task_id), "json")

                    self.assertEqual(result.model_calls[0].provider, provider_name)
                    self.assertEqual(result.model_calls[0].model, model_name)
                    self.assertFalse(result.model_calls[0].fallback_used)
                    self.assertEqual(status["provider"], provider_name)
                    self.assertEqual(exported["model_calls"][0]["provider"], provider_name)
                    self.assertEqual(exported["retrieved_chunks"][0]["content"], "")
                    self.assertNotIn("secret", json.dumps(exported).lower())


if __name__ == "__main__":
    unittest.main()
