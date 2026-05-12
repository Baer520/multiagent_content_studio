import unittest

from studio.agents.citation_verifier import verify_citations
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


if __name__ == "__main__":
    unittest.main()
