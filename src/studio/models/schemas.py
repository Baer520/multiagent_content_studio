from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    content: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    content: str
    score: float
    metadata: dict[str, str]
    source: str


@dataclass(frozen=True)
class Citation:
    citation_id: str
    chunk_id: str
    claim: str
    source: str
    evidence_text: str


@dataclass(frozen=True)
class QualityScores:
    retrieval_relevance: int
    context_coverage: int
    faithfulness: int
    citation_accuracy: int
    readability: int
    overall: int


@dataclass(frozen=True)
class IngestReport:
    collection_name: str
    indexed_documents: int
    chunk_count: int
    failed_documents: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ArticleResult:
    article: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    citation_passed: bool
