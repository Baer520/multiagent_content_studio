import unittest

from studio.ingestion.splitters import split_documents
from studio.models.schemas import Document


class SplitterTests(unittest.TestCase):
    def test_markdown_sections_keep_metadata(self):
        docs = [Document("# A\n\nalpha\n\n## B\n\nbeta", {"source": "x.md", "title": "x"})]
        chunks = split_documents(docs, chunk_size=50, chunk_overlap=5)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].metadata["section"], "A")
        self.assertIn("chunk_id", chunks[0].metadata)


if __name__ == "__main__":
    unittest.main()

