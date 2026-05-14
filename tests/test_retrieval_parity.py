import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from studio.evaluation.parity import run_retrieval_parity
from studio.vectorstores import LocalMilvusLikeStore


class RetrievalParityTests(unittest.TestCase):
    def test_matching_stores_pass_retrieval_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = LocalMilvusLikeStore(root / "reference")
            candidate = LocalMilvusLikeStore(root / "candidate")
            docs = [
                Document(
                    page_content="LangGraph models stateful agent workflows.",
                    metadata={"chunk_id": "c1", "source": "langgraph.md"},
                ),
                Document(
                    page_content="Milvus stores embeddings and metadata for RAG.",
                    metadata={"chunk_id": "c2", "source": "milvus.md"},
                ),
            ]
            reference.upsert_documents("notes", docs)
            candidate.upsert_documents("notes", docs)

            report = run_retrieval_parity(
                reference,
                candidate,
                collection_name="notes",
                queries=["stateful workflows", "embeddings metadata"],
                top_k=2,
            )

            self.assertTrue(report.passed, report.failures)
            self.assertEqual(report.total_queries, 2)
            self.assertEqual(report.matched_queries, 2)
            self.assertEqual(report.failures, [])

    def test_mismatched_stores_report_missing_candidate_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = LocalMilvusLikeStore(root / "reference")
            candidate = LocalMilvusLikeStore(root / "candidate")
            reference.upsert_documents(
                "notes",
                [
                    Document(
                        page_content="Milvus stores embeddings and metadata for RAG.",
                        metadata={"chunk_id": "c1", "source": "milvus.md"},
                    )
                ],
            )
            candidate.upsert_documents(
                "notes",
                [
                    Document(
                        page_content="LangGraph coordinates workflow nodes.",
                        metadata={"chunk_id": "c2", "source": "langgraph.md"},
                    )
                ],
            )

            report = run_retrieval_parity(
                reference,
                candidate,
                collection_name="notes",
                queries=["embeddings metadata"],
                top_k=1,
            )

            self.assertFalse(report.passed)
            self.assertEqual(report.total_queries, 1)
            self.assertEqual(report.matched_queries, 0)
            self.assertEqual(len(report.failures), 1)
            self.assertEqual(report.failures[0]["query"], "embeddings metadata")
            self.assertEqual(report.failures[0]["missing_chunk_ids"], ["c1"])


if __name__ == "__main__":
    unittest.main()
