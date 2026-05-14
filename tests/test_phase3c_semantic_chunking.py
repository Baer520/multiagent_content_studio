import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from studio.config import StudioConfig
from studio.evaluation.chunking import compare_chunking_strategies
from studio.ingestion.splitters import split_documents
from studio.studio import ContentStudio


class SemanticChunkingTests(unittest.TestCase):
    def test_default_recursive_chunking_metadata_is_stable(self):
        chunks = split_documents(
            [
                Document(
                    page_content="# Retrieval\n\nMilvus stores vectors and metadata.",
                    metadata={"source": "notes.md", "title": "Notes"},
                )
            ],
            chunk_size=80,
            chunk_overlap=5,
        )

        self.assertEqual(chunks[0].metadata["chunking_strategy"], "recursive")
        self.assertEqual(chunks[0].metadata["chunk_id"], "notes_0_0")

    def test_semantic_chunking_splits_topic_shifts_and_marks_metadata(self):
        chunks = split_documents(
            [
                Document(
                    page_content=(
                        "# Architecture\n\n"
                        "Milvus stores vector embeddings for retrieval.\n\n"
                        "Milvus metadata keeps source and page references.\n\n"
                        "DeepSeek writes grounded article drafts from retrieved context."
                    ),
                    metadata={"source": "notes.md", "title": "Notes"},
                )
            ],
            chunk_size=120,
            chunk_overlap=0,
            strategy="semantic",
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(chunk.metadata["chunking_strategy"] == "semantic" for chunk in chunks))
        self.assertEqual(len({chunk.metadata["chunk_id"] for chunk in chunks}), len(chunks))

    def test_studio_ingest_uses_configured_semantic_strategy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "notes.md").write_text(
                "# Retrieval\n\nMilvus stores vector embeddings.\n\nDeepSeek writes drafts.",
                encoding="utf-8",
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    chunking_strategy="semantic",
                )
            )

            report = studio.ingest_documents(docs, "notes")
            retrieved = studio.store.search("notes", "Milvus vectors", top_k=5)

            self.assertGreaterEqual(report.chunk_count, 1)
            self.assertTrue(retrieved)
            self.assertTrue(all(chunk.metadata["chunking_strategy"] == "semantic" for chunk in retrieved))


class ChunkingEvaluationTests(unittest.TestCase):
    def test_compare_chunking_strategies_returns_recursive_and_semantic_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "notes.md").write_text(
                "# Retrieval\n\nMilvus stores vector embeddings.\n\nDeepSeek writes grounded drafts.",
                encoding="utf-8",
            )
            golden_path = root / "golden_set.yaml"
            golden_path.write_text(
                """cases:
  - id: milvus
    question: "What stores vector embeddings?"
    expected_sources:
      - "notes.md"
    expected_coverage_points:
      - "Milvus"
""",
                encoding="utf-8",
            )

            report = compare_chunking_strategies(
                root_dir=root,
                documents_path=docs,
                golden_set_path=golden_path,
                collection_prefix="phase3c",
            )

            self.assertEqual({item.strategy for item in report.strategy_results}, {"recursive", "semantic"})
            self.assertEqual(report.total_cases, 1)
            self.assertIn(report.winner, {"recursive", "semantic", "tie"})


if __name__ == "__main__":
    unittest.main()
