import unittest

from studio.agents.citation_verifier import build_citation_report, verify_citations
from studio.models.schemas import Citation, RetrievedChunk


class CitationTests(unittest.TestCase):
    def test_valid_citation_passes(self):
        chunks = [RetrievedChunk("c1", "LangGraph 适合有状态工作流编排。", 1.0, {}, "source.md")]
        citations = [Citation("C1", "c1", "LangGraph 能编排有状态流程", "source.md", "有状态工作流")]
        self.assertTrue(verify_citations(citations, chunks))

    def test_missing_citation_fails(self):
        chunks = [RetrievedChunk("c1", "content", 1.0, {}, "source.md")]
        citations = [Citation("C1", "missing", "claim", "source.md", "content")]
        self.assertFalse(verify_citations(citations, chunks))

    def test_citation_without_evidence_text_fails(self):
        chunks = [RetrievedChunk("c1", "content", 1.0, {}, "source.md")]
        citations = [Citation("C1", "c1", "claim", "source.md", "")]
        self.assertFalse(verify_citations(citations, chunks))

    def test_citation_evidence_must_be_in_chunk_content(self):
        chunks = [RetrievedChunk("c1", "引用校验要求 evidence_text 来自原始 chunk。", 1.0, {}, "source.md")]
        citations = [Citation("C1", "c1", "引用必须可追溯", "source.md", "不相关证据")]
        self.assertFalse(verify_citations(citations, chunks))

    def test_citation_report_records_missing_empty_and_mismatched_evidence(self):
        chunks = [RetrievedChunk("c1", "Evidence must come from the cited chunk.", 1.0, {}, "source.md")]
        citations = [
            Citation("C1", "missing", "Missing chunk claim", "source.md", "Evidence"),
            Citation("C2", "c1", "Empty evidence claim", "source.md", ""),
            Citation("C3", "c1", "Mismatched evidence claim", "source.md", "not in chunk"),
        ]

        report = build_citation_report(citations, chunks)

        self.assertFalse(report.passed)
        self.assertEqual(report.total_citations, 3)
        self.assertEqual(report.valid_citations, 0)
        self.assertEqual(
            [issue.issue_type for issue in report.issues],
            ["missing_chunk", "empty_evidence", "evidence_not_in_chunk"],
        )

    def test_citation_report_flags_weak_support_as_warning(self):
        chunks = [RetrievedChunk("c1", "Milvus stores vectors and metadata for retrieval.", 1.0, {}, "source.md")]
        citations = [
            Citation(
                "C1",
                "c1",
                "LangGraph coordinates agent workflows",
                "source.md",
                "Milvus stores vectors",
            )
        ]

        report = build_citation_report(citations, chunks)

        self.assertTrue(report.passed)
        self.assertEqual(report.valid_citations, 1)
        self.assertEqual(report.warnings[0].issue_type, "weak_support")


if __name__ == "__main__":
    unittest.main()
