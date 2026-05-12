import unittest

from langchain_core.documents import Document

from studio.ingestion.splitters import split_documents


class SplitterTests(unittest.TestCase):
    def test_markdown_sections_keep_metadata(self):
        docs = [
            Document(
                page_content="# A\n\nalpha\n\n## B\n\nbeta",
                metadata={"source": "x.md", "title": "x"},
            )
        ]
        chunks = split_documents(docs, chunk_size=50, chunk_overlap=5)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].metadata["section"], "A")
        self.assertIn("chunk_id", chunks[0].metadata)

    def test_splitter_returns_langchain_documents(self):
        docs = [Document(page_content="# A\n\nalpha", metadata={"source": "x.md", "title": "x"})]
        chunks = split_documents(docs, chunk_size=50, chunk_overlap=5)
        self.assertTrue(chunks)
        self.assertIsInstance(chunks[0], Document)
        self.assertEqual(chunks[0].page_content, chunks[0].page_content.strip())


if __name__ == "__main__":
    unittest.main()
