from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from studio.models import RetrievedChunk


class SearchableStore(Protocol):
    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        ...


@dataclass(frozen=True)
class RetrievalParityReport:
    passed: bool
    total_queries: int
    matched_queries: int
    failures: list[dict[str, object]] = field(default_factory=list)


def run_retrieval_parity(
    reference_store: SearchableStore,
    candidate_store: SearchableStore,
    collection_name: str,
    queries: list[str],
    top_k: int = 5,
) -> RetrievalParityReport:
    failures: list[dict[str, object]] = []
    for query in queries:
        reference_hits = reference_store.search(collection_name, query, top_k)
        candidate_hits = candidate_store.search(collection_name, query, top_k)
        reference_chunk_ids = [hit.chunk_id for hit in reference_hits]
        candidate_chunk_ids = {hit.chunk_id for hit in candidate_hits}
        missing_chunk_ids = [
            chunk_id for chunk_id in reference_chunk_ids if chunk_id not in candidate_chunk_ids
        ]
        if missing_chunk_ids:
            failures.append(
                {
                    "query": query,
                    "missing_chunk_ids": missing_chunk_ids,
                    "reference_chunk_ids": reference_chunk_ids,
                    "candidate_chunk_ids": [hit.chunk_id for hit in candidate_hits],
                }
            )

    return RetrievalParityReport(
        passed=not failures,
        total_queries=len(queries),
        matched_queries=len(queries) - len(failures),
        failures=failures,
    )
