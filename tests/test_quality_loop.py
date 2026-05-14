import unittest

from studio.agents.citation_verifier import build_citation_report
from studio.agents.critic import build_quality_report
from studio.models.schemas import Citation, RetrievedChunk
from studio.retrieval.graders import grade_context


class QualityLoopTests(unittest.TestCase):
    def test_context_grader_marks_empty_context_as_insufficient(self):
        grade = grade_context("LangGraph workflows", [], [], expected_terms=["LangGraph"])

        self.assertEqual(grade.relevance_score, 0)
        self.assertEqual(grade.coverage_score, 0)
        self.assertTrue(grade.needs_more_context)
        self.assertEqual(grade.missing_terms, ["LangGraph"])

    def test_context_grader_scores_source_and_expected_term_coverage(self):
        chunks = [
            RetrievedChunk(
                "c1",
                "LangGraph supports stateful workflows.",
                0.9,
                {"section": "Intro"},
                "a.md",
            ),
            RetrievedChunk(
                "c2",
                "Milvus stores embeddings and metadata.",
                0.8,
                {"section": "Storage"},
                "b.md",
            ),
        ]
        citations = [Citation("C1", "c1", "LangGraph supports workflows", "a.md", "stateful workflows")]

        grade = grade_context(
            "LangGraph workflows",
            chunks,
            citations,
            expected_terms=["LangGraph", "metadata", "missing"],
        )

        self.assertGreaterEqual(grade.relevance_score, 60)
        self.assertGreaterEqual(grade.coverage_score, 60)
        self.assertEqual(grade.source_coverage, 2)
        self.assertEqual(grade.missing_terms, ["missing"])
        self.assertFalse(grade.needs_more_context)

    def test_quality_report_ready_when_citations_and_context_are_good(self):
        chunks = [
            RetrievedChunk(
                "c1",
                "LangGraph supports stateful workflows for agents.",
                0.9,
                {},
                "a.md",
            )
        ]
        citations = [
            Citation("C1", "c1", "LangGraph supports stateful workflows", "a.md", "stateful workflows")
        ]
        citation_report = build_citation_report(citations, chunks)
        context_grade = grade_context("LangGraph workflows", chunks, citations)

        quality = build_quality_report(citation_report, context_grade, "# Article\n\nBody")

        self.assertFalse(quality.rewrite_required)
        self.assertEqual(quality.next_action, "ready")
        self.assertGreaterEqual(quality.scores.overall, 70)

    def test_quality_report_requests_revision_for_citation_failure(self):
        chunks = [RetrievedChunk("c1", "Grounded evidence.", 0.9, {}, "a.md")]
        citations = [Citation("C1", "missing", "Unsupported claim", "a.md", "Grounded evidence")]
        citation_report = build_citation_report(citations, chunks)
        context_grade = grade_context("Unsupported claim", chunks, citations)

        quality = build_quality_report(citation_report, context_grade, "Short")

        self.assertTrue(quality.rewrite_required)
        self.assertEqual(quality.next_action, "revise_citations")
        self.assertLess(quality.scores.citation_accuracy, 100)

    def test_quality_report_requests_more_context_when_context_is_insufficient(self):
        citation_report = build_citation_report([], [])
        context_grade = grade_context("Missing topic", [], [])

        quality = build_quality_report(citation_report, context_grade, "Short")

        self.assertTrue(quality.rewrite_required)
        self.assertEqual(quality.next_action, "retrieve_more_context")


if __name__ == "__main__":
    unittest.main()
