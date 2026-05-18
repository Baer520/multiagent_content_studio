import unittest
from pathlib import Path

from studio.release import build_release_info


class PortfolioDocsTests(unittest.TestCase):
    def test_portfolio_documents_exist_and_describe_demo_flow(self):
        required_docs = [
            Path("README.md"),
            Path("docs/portfolio_story.md"),
            Path("docs/demo_script.md"),
        ]

        for doc in required_docs:
            self.assertTrue(doc.exists(), str(doc))
            text = doc.read_text(encoding="utf-8")
            for keyword in ("doctor", "release-info", "demo", "evaluate"):
                self.assertIn(keyword, text, f"{keyword} missing from {doc}")

    def test_release_info_points_to_portfolio_docs(self):
        info = build_release_info()

        self.assertIn("docs/portfolio_story.md", info.docs)
        self.assertIn("docs/demo_script.md", info.docs)

    def test_portfolio_examples_are_available(self):
        docs_dir = Path("examples/portfolio_docs")
        golden_set = Path("examples/portfolio_golden_set.yaml")

        self.assertTrue(docs_dir.exists())
        self.assertGreaterEqual(len(list(docs_dir.glob("*.md"))), 2)
        self.assertTrue(golden_set.exists())
        self.assertIn("cases:", golden_set.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
