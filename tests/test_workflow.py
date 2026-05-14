import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from studio.config import StudioConfig
from studio.models.schemas import PdfParseReport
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
            self.assertIsNotNone(result.citation_report)
            self.assertIsNotNone(result.context_grade)
            self.assertIsNotNone(result.quality_report)
            self.assertEqual(result.quality_report.next_action, "ready")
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

    def test_ingest_report_includes_pdf_parse_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            pdf_path = docs / "paper.pdf"
            pdf_path.write_bytes(b"not a pdf")
            (docs / "note.md").write_text("# Note\n\nMarkdown still indexes.", encoding="utf-8")
            config = StudioConfig(root_dir=root, index_dir=root / "indexes")
            studio = ContentStudio(config)

            report = studio.ingest_documents(docs, "notes")

            self.assertEqual(report.indexed_documents, 1)
            self.assertEqual(report.chunk_count, 1)
            self.assertEqual(report.failed_documents, [pdf_path.as_posix()])
            self.assertEqual(len(report.pdf_reports), 1)
            self.assertEqual(report.pdf_reports[0].status, "failed")

    def test_local_backend_can_retrieve_pdf_page_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = StudioConfig(root_dir=root, index_dir=root / "indexes")
            studio = ContentStudio(config)
            chunks = [
                Document(
                    page_content="PDF metadata should survive indexing.",
                    metadata={
                        "chunk_id": "paper_7_0_0",
                        "source": "paper.pdf",
                        "title": "paper",
                        "file_type": ".pdf",
                        "page": 7,
                        "section": "Metadata",
                    },
                )
            ]

            studio.store.upsert_documents("pdfs", chunks)
            retrieved = studio.store.search("pdfs", "metadata", 1)

            self.assertEqual(retrieved[0].metadata["file_type"], ".pdf")
            self.assertEqual(retrieved[0].metadata["page"], 7)
            self.assertEqual(retrieved[0].metadata["section"], "Metadata")

    def test_to_dict_serializes_pdf_parse_report(self):
        report = PdfParseReport(
            source="paper.pdf",
            pages_total=1,
            pages_loaded=1,
            pages_failed=[],
            empty_pages=[],
            status="ok",
            error_summary=None,
        )

        payload = ContentStudio.to_dict(report)

        self.assertEqual(payload["source"], "paper.pdf")
        self.assertEqual(payload["status"], "ok")


if __name__ == "__main__":
    unittest.main()
