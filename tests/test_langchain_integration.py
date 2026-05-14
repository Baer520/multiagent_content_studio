import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from pypdf import PdfWriter

from studio.ingestion.loaders import load_documents, load_documents_with_report
from studio.ingestion.splitters import split_documents


class LangChainIntegrationTests(unittest.TestCase):
    def test_loader_returns_langchain_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.md"
            path.write_text("# LangChain\n\nRAG uses documents.", encoding="utf-8")
            docs = load_documents(path)
            self.assertEqual(len(docs), 1)
            self.assertIsInstance(docs[0], Document)
            self.assertEqual(docs[0].page_content, "# LangChain\n\nRAG uses documents.")
            self.assertEqual(docs[0].metadata["source"], path.as_posix())
            self.assertEqual(docs[0].metadata["title"], "note")
            self.assertEqual(docs[0].metadata["file_type"], ".md")

    def test_text_loader_standardizes_txt_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("RAG uses retrieved context.", encoding="utf-8")
            docs = load_documents(path)
            self.assertEqual(len(docs), 1)
            self.assertIsInstance(docs[0], Document)
            self.assertEqual(docs[0].page_content, "RAG uses retrieved context.")
            self.assertEqual(docs[0].metadata["source"], path.as_posix())
            self.assertEqual(docs[0].metadata["title"], "note")
            self.assertEqual(docs[0].metadata["file_type"], ".txt")

    def test_pdf_loader_returns_page_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.pdf"
            path.write_bytes(b"%PDF mocked by loader")

            with patch("studio.ingestion.loaders.PyPDFLoader") as loader_cls:
                loader_cls.return_value.load.return_value = [
                    Document(page_content="PDF text", metadata={"page": 0})
                ]
                docs = load_documents(path)

            self.assertEqual(len(docs), 1)
            self.assertIsInstance(docs[0], Document)
            self.assertEqual(docs[0].metadata["source"], path.as_posix())
            self.assertEqual(docs[0].metadata["title"], "paper")
            self.assertEqual(docs[0].metadata["file_type"], ".pdf")
            self.assertEqual(docs[0].metadata["page"], 0)

    def test_pdf_loader_reports_empty_pages_without_indexing_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            with path.open("wb") as output:
                writer.write(output)

            docs, pdf_reports, failed_documents = load_documents_with_report(path)

            self.assertEqual(docs, [])
            self.assertEqual(failed_documents, [])
            self.assertEqual(len(pdf_reports), 1)
            self.assertEqual(pdf_reports[0].source, path.as_posix())
            self.assertEqual(pdf_reports[0].pages_total, 1)
            self.assertEqual(pdf_reports[0].pages_loaded, 0)
            self.assertEqual(pdf_reports[0].empty_pages, [0])
            self.assertEqual(pdf_reports[0].pages_failed, [])
            self.assertEqual(pdf_reports[0].status, "empty")

    def test_broken_pdf_is_reported_without_blocking_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broken = root / "broken.pdf"
            broken.write_bytes(b"not a pdf")
            note = root / "note.md"
            note.write_text("# Note\n\nMarkdown still indexes.", encoding="utf-8")

            docs, pdf_reports, failed_documents = load_documents_with_report(root)

            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["source"], note.as_posix())
            self.assertEqual(failed_documents, [broken.as_posix()])
            self.assertEqual(len(pdf_reports), 1)
            self.assertEqual(pdf_reports[0].source, broken.as_posix())
            self.assertEqual(pdf_reports[0].status, "failed")
            self.assertIn("not a pdf", pdf_reports[0].error_summary.lower())

    def test_pdf_chunks_keep_page_metadata_and_infer_section_from_text(self):
        docs = [
            Document(
                page_content="Executive Summary\n\nPDF content supports grounded retrieval.",
                metadata={
                    "source": "paper.pdf",
                    "title": "paper",
                    "file_type": ".pdf",
                    "page": 2,
                },
            )
        ]

        chunks = split_documents(docs, chunk_size=80, chunk_overlap=10)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["source"], "paper.pdf")
        self.assertEqual(chunks[0].metadata["file_type"], ".pdf")
        self.assertEqual(chunks[0].metadata["page"], 2)
        self.assertEqual(chunks[0].metadata["section"], "Executive Summary")
        self.assertIn("paper_2_0_0", chunks[0].metadata["chunk_id"])

    def test_pdf_section_falls_back_to_page_label_when_title_is_missing(self):
        docs = [
            Document(
                page_content="This paragraph is long enough that it should not be treated as a heading "
                "because the first line is descriptive body text rather than a short title.",
                metadata={"source": "paper.pdf", "file_type": ".pdf", "page": 3},
            )
        ]

        chunks = split_documents(docs, chunk_size=120, chunk_overlap=10)

        self.assertEqual(chunks[0].metadata["section"], "page_3")
        self.assertIn("doc_3_0_0", chunks[0].metadata["chunk_id"])

    def test_split_documents_uses_langchain_document_contract(self):
        docs = [
            Document(
                page_content="# LangChain\n\nRAG uses documents.",
                metadata={"source": "note.md", "title": "note"},
            )
        ]
        chunks = split_documents(docs, chunk_size=80, chunk_overlap=10)
        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], Document)
        self.assertEqual(chunks[0].page_content, "LangChain\n\nRAG uses documents.")
        self.assertEqual(chunks[0].metadata["section"], "LangChain")


if __name__ == "__main__":
    unittest.main()
