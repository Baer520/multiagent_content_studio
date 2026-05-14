from __future__ import annotations

from dataclasses import dataclass, field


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
class PdfParseReport:
    source: str
    pages_total: int
    pages_loaded: int
    pages_failed: list[int] = field(default_factory=list)
    empty_pages: list[int] = field(default_factory=list)
    status: str = "ok"
    error_summary: str | None = None


@dataclass(frozen=True)
class IngestReport:
    collection_name: str
    indexed_documents: int
    chunk_count: int
    failed_documents: list[str] = field(default_factory=list)
    pdf_reports: list[PdfParseReport] = field(default_factory=list)


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    chunk_count: int
    backend: str
    index_path: str | None
    milvus_uri: str | None
    vector_field: str
    primary_key: str
    metric_type: str
    metadata_fields: list[str]


@dataclass(frozen=True)
class ArticleResult:
    article: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    citation_passed: bool
    task_id: str | None = None
    status: str | None = None
    model_calls: list["ModelCallSummary"] = field(default_factory=list)
    trace_events: list["TraceEvent"] = field(default_factory=list)
    fallback_reason: str | None = None


@dataclass(frozen=True)
class ModelCallSummary:
    provider: str
    model: str
    retry_count: int = 0
    latency_ms: int = 0
    fallback_used: bool = False
    error_summary: str | None = None


@dataclass(frozen=True)
class TraceEvent:
    task_id: str
    step: str
    provider: str | None = None
    model: str | None = None
    latency_ms: int = 0
    retry_count: int = 0
    chunk_refs: list[dict[str, str]] = field(default_factory=list)
    error_summary: str | None = None


@dataclass(frozen=True)
class RunRecord:
    task_id: str
    status: str
    topic: str
    collection_name: str
    article: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    model_calls: list[ModelCallSummary]
    trace_events: list[TraceEvent]
    citation_passed: bool
    fallback_reason: str | None
    created_at: str | None = None
