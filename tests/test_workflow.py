import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import StudioConfig
from studio.studio import ContentStudio


class WorkflowTests(unittest.TestCase):
    def test_mvp_ingest_and_create_article(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph 适合有状态 Agent 工作流编排。",
                encoding="utf-8",
            )
            config = StudioConfig(root_dir=root, index_dir=root / "indexes", default_top_k=3)
            studio = ContentStudio(config)
            report = studio.ingest_documents(docs, "notes")
            result = studio.create_article("LangGraph 工作流", "notes")
            self.assertEqual(report.indexed_documents, 1)
            self.assertGreater(report.chunk_count, 0)
            self.assertTrue(result.citation_passed)
            self.assertIn("# LangGraph 工作流", result.article)

    def test_content_studio_uses_configured_vector_store_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = StudioConfig(
                root_dir=Path(tmp),
                index_dir=Path(tmp) / "indexes",
                vector_store_backend="milvus",
                milvus_uri="http://milvus.example:19530",
                embedding_model_name="BAAI/bge-small-zh-v1.5",
                embedding_dimension=512,
            )

            with patch("studio.studio.build_vector_store") as build_store:
                build_store.return_value = object()
                studio = ContentStudio(config)

            build_store.assert_called_once_with(config)
            self.assertIs(studio.store, build_store.return_value)


if __name__ == "__main__":
    unittest.main()
