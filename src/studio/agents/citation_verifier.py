from __future__ import annotations

from studio.models.schemas import Citation, RetrievedChunk


def verify_citations(citations: list[Citation], chunks: list[RetrievedChunk]) -> bool:
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if not citations:
        return False
    for citation in citations:
        chunk = chunk_by_id.get(citation.chunk_id)
        if chunk is None:
            return False
        if not citation.evidence_text.strip():
            return False
        if citation.evidence_text not in chunk.content:
            return False
    return True
