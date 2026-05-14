import tempfile
import unittest
from pathlib import Path

from studio.models import (
    Citation,
    CitationReport,
    ContextGrade,
    ModelCallSummary,
    QualityReport,
    QualityScores,
    RetrievedChunk,
    RerankSummary,
    RunRecord,
    TraceEvent,
)
from studio.runs import LocalRunStore, export_run_markdown


class RunStoreTests(unittest.TestCase):
    def test_saves_and_loads_run_record_without_chunk_content_or_api_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalRunStore(Path(tmp))
            record = RunRecord(
                task_id="task_123",
                status="succeeded",
                topic="Phase 2B",
                collection_name="notes",
                article="# Phase 2B\n\nBody",
                citations=[
                    Citation(
                        citation_id="C1",
                        chunk_id="c1",
                        claim="Milvus stores vectors.",
                        source="note.md",
                        evidence_text="Milvus stores vectors.",
                    )
                ],
                retrieved_chunks=[
                    RetrievedChunk(
                        chunk_id="c1",
                        content="secret raw chunk text",
                        score=0.9,
                        metadata={"source": "note.md", "section": "Intro"},
                        source="note.md",
                    )
                ],
                model_calls=[
                    ModelCallSummary(
                        provider="deepseek",
                        model="deepseek-chat",
                        retry_count=1,
                        latency_ms=25,
                        fallback_used=False,
                    )
                ],
                trace_events=[
                    TraceEvent(
                        task_id="task_123",
                        step="write",
                        provider="deepseek",
                        model="deepseek-chat",
                        chunk_refs=[{"chunk_id": "c1", "source": "note.md"}],
                    )
                ],
                citation_passed=True,
                fallback_reason=None,
                citation_report=CitationReport(
                    passed=True,
                    total_citations=1,
                    valid_citations=1,
                ),
                context_grade=ContextGrade(
                    relevance_score=90,
                    coverage_score=80,
                    source_coverage=1,
                ),
                quality_report=QualityReport(
                    scores=QualityScores(
                        retrieval_relevance=90,
                        context_coverage=80,
                        faithfulness=100,
                        citation_accuracy=100,
                        readability=80,
                        overall=90,
                    ),
                    rewrite_required=False,
                    next_action="ready",
                    summary="Quality checks passed.",
                ),
                rerank_summary=RerankSummary(
                    provider="bge",
                    model="BAAI/bge-reranker-base",
                    candidate_count=6,
                    returned_count=2,
                    latency_ms=12,
                    fallback_used=False,
                ),
            )

            store.save(record)
            loaded = store.load("task_123")

            self.assertEqual(loaded.task_id, "task_123")
            self.assertEqual(loaded.retrieved_chunks[0].content, "")
            self.assertEqual(loaded.quality_report.next_action, "ready")
            self.assertEqual(loaded.rerank_summary.provider, "bge")
            payload = (Path(tmp) / "task_123.json").read_text(encoding="utf-8")
            self.assertNotIn("secret raw chunk text", payload)
            self.assertNotIn("api_key", payload.lower())

    def test_exports_markdown_with_article_and_citations(self):
        record = RunRecord(
            task_id="task_123",
            status="succeeded",
            topic="Phase 2B",
            collection_name="notes",
            article="# Phase 2B\n\nBody",
            citations=[
                Citation(
                    citation_id="C1",
                    chunk_id="c1",
                    claim="Claim",
                    source="note.md",
                    evidence_text="Evidence",
                )
            ],
            retrieved_chunks=[],
            model_calls=[],
            trace_events=[],
            citation_passed=True,
            fallback_reason=None,
            quality_report=QualityReport(
                scores=QualityScores(
                    retrieval_relevance=90,
                    context_coverage=80,
                    faithfulness=100,
                    citation_accuracy=100,
                    readability=80,
                    overall=90,
                ),
                rewrite_required=False,
                next_action="ready",
                summary="Quality checks passed.",
            ),
        )

        markdown = export_run_markdown(record)

        self.assertIn("# Phase 2B", markdown)
        self.assertIn("## Citations", markdown)
        self.assertIn("- [C1] note.md / c1", markdown)
        self.assertIn("## Quality", markdown)
        self.assertIn("Overall: 90", markdown)

    def test_missing_task_id_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalRunStore(Path(tmp))

            with self.assertRaisesRegex(FileNotFoundError, "Run does not exist"):
                store.load("missing")


if __name__ == "__main__":
    unittest.main()
