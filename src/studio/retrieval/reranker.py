from __future__ import annotations

from studio.models.schemas import RetrievedChunk


def identity_rerank(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)

