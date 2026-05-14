from __future__ import annotations

import re

from studio.models.schemas import Citation, CitationIssue, CitationReport, RetrievedChunk


def verify_citations(citations: list[Citation], chunks: list[RetrievedChunk]) -> bool:
    return build_citation_report(citations, chunks).passed


def build_citation_report(citations: list[Citation], chunks: list[RetrievedChunk]) -> CitationReport:
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if not citations:
        return CitationReport(
            passed=False,
            total_citations=0,
            valid_citations=0,
            issues=[
                CitationIssue(
                    citation_id="",
                    chunk_id="",
                    issue_type="missing_citations",
                    message="No citations were produced.",
                )
            ],
        )
    issues: list[CitationIssue] = []
    warnings: list[CitationIssue] = []
    valid_citations = 0
    for citation in citations:
        chunk = chunk_by_id.get(citation.chunk_id)
        if chunk is None:
            issues.append(
                CitationIssue(
                    citation_id=citation.citation_id,
                    chunk_id=citation.chunk_id,
                    issue_type="missing_chunk",
                    message="Citation references a chunk that was not retrieved.",
                )
            )
            continue
        if not citation.evidence_text.strip():
            issues.append(
                CitationIssue(
                    citation_id=citation.citation_id,
                    chunk_id=citation.chunk_id,
                    issue_type="empty_evidence",
                    message="Citation evidence_text is empty.",
                )
            )
            continue
        if citation.evidence_text not in chunk.content:
            issues.append(
                CitationIssue(
                    citation_id=citation.citation_id,
                    chunk_id=citation.chunk_id,
                    issue_type="evidence_not_in_chunk",
                    message="Citation evidence_text is not an exact substring of the cited chunk.",
                )
            )
            continue
        valid_citations += 1
        if _overlap_ratio(citation.claim, citation.evidence_text) < 0.2:
            warnings.append(
                CitationIssue(
                    citation_id=citation.citation_id,
                    chunk_id=citation.chunk_id,
                    issue_type="weak_support",
                    message="Claim and evidence have low lexical overlap.",
                    severity="warning",
                )
            )
    return CitationReport(
        passed=not issues and valid_citations > 0,
        total_citations=len(citations),
        valid_citations=valid_citations,
        issues=issues,
        warnings=warnings,
    )


def _overlap_ratio(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def _tokens(text: str) -> set[str]:
    english = re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    return set(english + chinese)
