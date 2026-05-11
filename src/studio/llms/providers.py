from __future__ import annotations

from studio.models.schemas import Citation, RetrievedChunk


class LocalDraftProvider:
    provider_name = "local"
    model_name = "deterministic-fallback"

    def generate_article(self, topic: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        lines = [f"# {topic}", "", "## Key Findings"]
        citations: list[Citation] = []
        for index, chunk in enumerate(chunks, start=1):
            citation_id = f"C{index}"
            claim = _first_sentence(chunk.content)
            evidence_text = _evidence_excerpt(chunk.content)
            lines.append(f"- {claim} [{citation_id}]")
            citations.append(
                Citation(
                    citation_id=citation_id,
                    chunk_id=chunk.chunk_id,
                    claim=claim,
                    source=chunk.source,
                    evidence_text=evidence_text,
                )
            )
        if not chunks:
            lines.append("- Insufficient retrieved context to produce grounded claims.")
        return "\n".join(lines), citations


def _first_sentence(text: str) -> str:
    normalized = " ".join(text.split())
    for marker in ("。", ". "):
        if marker in normalized:
            return normalized.split(marker, 1)[0].strip() + marker.strip()
    return normalized[:180]


def _evidence_excerpt(text: str) -> str:
    paragraphs = [paragraph.strip() for paragraph in text.strip().split("\n\n") if paragraph.strip()]
    if len(paragraphs) > 1:
        return paragraphs[1]
    if paragraphs:
        return paragraphs[0][:180]
    return ""
