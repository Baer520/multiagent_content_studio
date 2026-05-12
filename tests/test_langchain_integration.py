import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfWriter

from studio.ingestion.loaders import load_documents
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
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            with path.open("wb") as output:
                writer.write(output)

            docs = load_documents(path)

            self.assertEqual(len(docs), 1)
            self.assertIsInstance(docs[0], Document)
            self.assertEqual(docs[0].metadata["source"], path.as_posix())
            self.assertEqual(docs[0].metadata["title"], "paper")
            self.assertEqual(docs[0].metadata["file_type"], ".pdf")
            self.assertEqual(docs[0].metadata["page"], 0)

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
