import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import StudioConfig
from studio.models import RerankSummary
from studio.studio import ContentStudio


class FakeReranker:
    def rerank(self, query, chunks, top_n):
        return type(
            "Result",
            (),
            {
                "chunks": list(reversed(chunks))[:top_n],
                "summary": RerankSummary(
                    provider="bge",
                    model="fake-reranker",
                    candidate_count=len(chunks),
                    returned_count=top_n,
                    latency_ms=1,
                ),
            },
        )()


class Phase3BWorkflowTests(unittest.TestCase):
    def test_create_persists_rerank_summary_and_trace_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# Retrieval\n\nAlpha beta retrieval.\n\nGamma delta reranking.",
                encoding="utf-8",
            )
            config = StudioConfig(
                root_dir=root,
                index_dir=root / "indexes",
                default_top_k=1,
                reranker_provider="bge",
                reranker_model_name="fake-reranker",
                reranker_top_n=1,
                reranker_candidate_multiplier=3,
                trace_mode="metadata_only",
            )
            studio = ContentStudio(config)
            studio.ingest_documents(docs, "notes")

            with patch("studio.studio.BgeReranker", return_value=FakeReranker()):
                result = studio.create_article("retrieval", "notes")

            self.assertEqual(result.rerank_summary.provider, "bge")
            self.assertEqual(result.rerank_summary.model, "fake-reranker")
            self.assertEqual(result.rerank_summary.returned_count, 1)
            loaded = studio.run_store.load(result.task_id)
            self.assertEqual(loaded.rerank_summary.provider, "bge")
            self.assertTrue(any(event.step == "rerank" for event in result.trace_events))


if __name__ == "__main__":
    unittest.main()
