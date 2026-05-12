import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
