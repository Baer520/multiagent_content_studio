from __future__ import annotations

from studio.models.schemas import Citation, ContextGrade, RetrievedChunk


def has_sufficient_context(chunks: list[RetrievedChunk], min_chunks: int = 1) -> bool:
    return len(chunks) >= min_chunks


def grade_context(
    topic: str,
    chunks: list[RetrievedChunk],
    citations: list[Citation],
    expected_terms: list[str] | None = None,
) -> ContextGrade:
    if not chunks:
        return ContextGrade(
            relevance_score=0,
            coverage_score=0,
            source_coverage=0,
            missing_terms=list(expected_terms or []),
            needs_more_context=True,
        )

    content = " ".join([topic, *(chunk.content for chunk in chunks)]).lower()
    expected = list(expected_terms or [])
    missing_terms = [term for term in expected if term.lower() not in content]
    source_coverage = len({chunk.source for chunk in chunks if chunk.source})
    cited_chunk_ids = {citation.chunk_id for citation in citations}
    cited_coverage = len(cited_chunk_ids & {chunk.chunk_id for chunk in chunks}) / max(len(chunks), 1)
    average_score = sum(max(chunk.score, 0.0) for chunk in chunks) / len(chunks)
    term_coverage = 1.0 if not expected else (len(expected) - len(missing_terms)) / len(expected)

    relevance_score = min(100, int((average_score * 70) + (term_coverage * 30)))
    coverage_score = min(100, int((min(source_coverage, 2) / 2 * 40) + (cited_coverage * 30) + (term_coverage * 30)))
    return ContextGrade(
        relevance_score=relevance_score,
        coverage_score=coverage_score,
        source_coverage=source_coverage,
        missing_terms=missing_terms,
        needs_more_context=coverage_score < 50 or relevance_score < 40,
    )
