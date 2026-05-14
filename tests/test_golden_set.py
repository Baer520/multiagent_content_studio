import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import StudioConfig
from studio.evaluation.golden import load_golden_set, run_golden_set
from studio.models import RerankSummary
from studio.studio import ContentStudio


class FakeReranker:
    def rerank(self, query, chunks, top_n):
        return type(
            "Result",
            (),
            {
                "chunks": chunks[:top_n],
                "summary": RerankSummary(
                    provider="bge",
                    model="fake-reranker",
                    candidate_count=len(chunks),
                    returned_count=min(top_n, len(chunks)),
                ),
            },
        )()


class GoldenSetTests(unittest.TestCase):
    def test_loads_examples_golden_set(self):
        cases = load_golden_set(Path("examples/golden_set.yaml"))
        self.assertGreaterEqual(len(cases), 5)
        self.assertIn("question", cases[0])
        self.assertIn("expected_sources", cases[0])
        self.assertIn("expected_coverage_points", cases[0])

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
    expected_coverage_points:
      - "stateful"
  - id: citations
    question: "Why use citations?"
    expected_sources:
      - "langgraph_rag.md"
    must_include_terms:
      - "citations"
    expected_coverage_points:
      - "retrieved context"
  - id: milvus
    question: "What does Milvus store?"
    expected_sources:
      - "langgraph_rag.md"
    must_include_terms:
      - "metadata"
    expected_chunk_ids:
      - "langgraph_rag_0_0"
    expected_coverage_points:
      - "embeddings"
""",
                encoding="utf-8",
            )
            studio = ContentStudio(StudioConfig(root_dir=root, index_dir=root / "indexes", default_top_k=3))
            studio.ingest_documents(docs, "notes")
            report = run_golden_set(studio, golden_path, "notes")
            self.assertTrue(report.passed, report.failures)
            self.assertEqual(report.total_cases, 3)
            self.assertEqual(len(report.case_results), 3)
            self.assertTrue(all(case.retrieval_hit for case in report.case_results))
            self.assertTrue(all(case.citation_accuracy >= 100 for case in report.case_results))
            self.assertTrue(all(case.coverage_score >= 50 for case in report.case_results))

    def test_golden_set_case_results_include_rerank_provider_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "langgraph_rag.md").write_text(
                "# LangGraph\n\nLangGraph models stateful workflows.",
                encoding="utf-8",
            )
            golden_path = root / "golden_set.yaml"
            golden_path.write_text(
                """cases:
  - id: stateful_workflows
    question: "What does LangGraph model?"
    expected_sources:
      - "langgraph_rag.md"
    expected_coverage_points:
      - "stateful"
""",
                encoding="utf-8",
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    default_top_k=1,
                    reranker_provider="bge",
                    reranker_model_name="fake-reranker",
                )
            )
            studio.ingest_documents(docs, "notes")

            with patch("studio.studio.BgeReranker", return_value=FakeReranker()):
                report = run_golden_set(studio, golden_path, "notes")

            self.assertEqual(report.case_results[0].rerank_provider, "bge")
            self.assertFalse(report.case_results[0].rerank_fallback_used)


if __name__ == "__main__":
    unittest.main()
