from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Protocol

from studio.models.schemas import RerankSummary, RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> "RerankerResult":
        ...


@dataclass(frozen=True)
class RerankerResult:
    chunks: list[RetrievedChunk]
    summary: RerankSummary


def identity_rerank(query: str, chunks: list[RetrievedChunk], top_n: int | None = None) -> RerankerResult:
    ranked = sorted(chunks, key=lambda chunk: chunk.score, reverse=True)
    returned = ranked[:top_n] if top_n is not None else ranked
    return RerankerResult(
        chunks=returned,
        summary=RerankSummary(
            provider="none",
            model=None,
            candidate_count=len(chunks),
            returned_count=len(returned),
        ),
    )


class BgeReranker:
    def __init__(self, model_name: str, cross_encoder: object | None = None):
        self.model_name = model_name
        if cross_encoder is None:
            from sentence_transformers import CrossEncoder

            cross_encoder = CrossEncoder(model_name)
        self.cross_encoder = cross_encoder

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> RerankerResult:
        start = time.perf_counter()
        try:
            pairs = [[query, chunk.content] for chunk in chunks]
            scores = list(self.cross_encoder.predict(pairs))
            ranked = [
                chunk
                for _, chunk in sorted(
                    zip(scores, chunks),
                    key=lambda item: float(item[0]),
                    reverse=True,
                )
            ]
            returned = ranked[:top_n]
            return RerankerResult(
                chunks=returned,
                summary=RerankSummary(
                    provider="bge",
                    model=self.model_name,
                    candidate_count=len(chunks),
                    returned_count=len(returned),
                    latency_ms=_elapsed_ms(start),
                ),
            )
        except Exception as exc:
            fallback = identity_rerank(query, chunks, top_n)
            return RerankerResult(
                chunks=fallback.chunks,
                summary=RerankSummary(
                    provider="bge",
                    model=self.model_name,
                    candidate_count=len(chunks),
                    returned_count=len(fallback.chunks),
                    latency_ms=_elapsed_ms(start),
                    fallback_used=True,
                    error_summary=f"{type(exc).__name__}: reranker failed",
                ),
            )


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
