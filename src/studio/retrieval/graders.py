from __future__ import annotations

from studio.models.schemas import RetrievedChunk


def has_sufficient_context(chunks: list[RetrievedChunk], min_chunks: int = 1) -> bool:
    return len(chunks) >= min_chunks

