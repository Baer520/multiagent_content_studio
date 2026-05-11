from __future__ import annotations

from studio.models.schemas import RetrievedChunk


def build_outline(topic: str, chunks: list[RetrievedChunk]) -> list[str]:
    if not chunks:
        return [topic, "Context gaps", "Next steps"]
    sections = [chunk.metadata.get("section") or chunk.metadata.get("title") or topic for chunk in chunks]
    return list(dict.fromkeys(sections))

