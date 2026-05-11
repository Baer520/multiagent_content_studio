import tempfile
import unittest
from pathlib import Path

from studio.config import StudioConfig
from studio.evaluation.golden import load_golden_set, run_golden_set
from studio.studio import ContentStudio


class GoldenSetTests(unittest.TestCase):
    def test_loads_examples_golden_set(self):
        cases = load_golden_set(Path("examples/golden_set.yaml"))
        self.assertGreaterEqual(len(cases), 3)
        self.assertIn("question", cases[0])
        self.assertIn("expected_sources", cases[0])

    def test_golden_set_hits_expected_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "langgraph_rag.md").write_text(
                "# LangGraph Agentic RAG\n\n"
                "LangGraph models stateful agent workflows with graph nodes and conditional edges.\n\n"
                "Grounded generation uses retrieved context for factual claims and citations.\n\n"
                "Milvus stores embeddings and metadata for retrieval augmented generation.",
                encoding="utf-8",
            )
            golden_path = root / "golden_set.yaml"
            golden_path.write_text(
                """cases:
  - id: stateful_workflows
    question: "What does LangGraph model?"
    expected_sources:
      - "langgraph_rag.md"
    must_include_terms:
      - "stateful"
  - id: citations
    question: "Why use citations?"
    expected_sources:
      - "langgraph_rag.md"
    must_include_terms:
      - "citations"
  - id: milvus
    question: "What does Milvus store?"
    expected_sources:
      - "langgraph_rag.md"
    must_include_terms:
      - "metadata"
""",
                encoding="utf-8",
            )
            studio = ContentStudio(StudioConfig(root_dir=root, index_dir=root / "indexes", default_top_k=3))
            studio.ingest_documents(docs, "notes")
            report = run_golden_set(studio, golden_path, "notes")
            self.assertTrue(report.passed, report.failures)
            self.assertEqual(report.total_cases, 3)


if __name__ == "__main__":
    unittest.main()
