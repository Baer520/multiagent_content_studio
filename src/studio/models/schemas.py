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
class CitationIssue:
    citation_id: str
    chunk_id: str
    issue_type: str
    message: str
    severity: str = "error"


@dataclass(frozen=True)
class CitationReport:
    passed: bool
    total_citations: int
    valid_citations: int
    issues: list[CitationIssue] = field(default_factory=list)
    warnings: list[CitationIssue] = field(default_factory=list)


@dataclass(frozen=True)
class ContextGrade:
    relevance_score: int
    coverage_score: int
    source_coverage: int
    missing_terms: list[str] = field(default_factory=list)
    needs_more_context: bool = False


@dataclass(frozen=True)
class QualityReport:
    scores: QualityScores
    rewrite_required: bool
    next_action: str
    summary: str


@dataclass(frozen=True)
class RerankSummary:
    provider: str
    model: str | None
    candidate_count: int
    returned_count: int
    latency_ms: int = 0
    fallback_used: bool = False
    error_summary: str | None = None


@dataclass(frozen=True)
class AgenticLoopSummary:
    iterations: int
    query_count: int
    retrieved_count: int
    needs_more_retrieval: bool
    stop_reason: str
    route_decisions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class JudgeSummary:
    provider: str
    model: str | None
    latency_ms: int = 0
    retry_count: int = 0
    fallback_used: bool = False
    error_summary: str | None = None


@dataclass(frozen=True)
class ToolCallSummary:
    tool_name: str
    status: str
    latency_ms: int = 0
    citation_id: str | None = None
    chunk_id: str | None = None
    source: str | None = None
    input_summary: dict[str, object] = field(default_factory=dict)
    output_summary: dict[str, object] = field(default_factory=dict)
    error_summary: str | None = None


@dataclass(frozen=True)
class TraceDeliverySummary:
    status: str
    enabled: bool = False
    submitted_count: int = 0
    project: str | None = None
    error_summary: str | None = None


@dataclass(frozen=True)
class EvaluationDeliverySummary:
    status: str
    enabled: bool = False
    submitted_count: int = 0
    dataset_name: str | None = None
    project: str | None = None
    error_summary: str | None = None


@dataclass(frozen=True)
class NodeRouteSummary:
    node: str
    provider: str
    model: str | None
    fallback_used: bool = False
    error_summary: str | None = None


@dataclass(frozen=True)
class RoutingSummary:
    mode: str
    routes: list[NodeRouteSummary] = field(default_factory=list)


@dataclass(frozen=True)
class BudgetSummary:
    max_budget_usd: float
    estimated_cost_usd: float = 0.0
    within_budget: bool = True
    provider_count: int = 0
    fallback_count: int = 0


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
    index_type: str | None = None
    index_params: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CollectionOperationReport:
    operation: str
    collection_name: str
    backend: str
    succeeded: bool
    chunk_count_before: int = 0
    error_summary: str | None = None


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
    citation_report: CitationReport | None = None
    context_grade: ContextGrade | None = None
    quality_report: QualityReport | None = None
    rerank_summary: RerankSummary | None = None
    agentic_loop_summary: AgenticLoopSummary | None = None
    judge_summary: JudgeSummary | None = None
    tool_calls: list[ToolCallSummary] = field(default_factory=list)
    trace_delivery_summary: TraceDeliverySummary | None = None
    routing_summary: RoutingSummary | None = None
    budget_summary: BudgetSummary | None = None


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
    citation_report: CitationReport | None = None
    context_grade: ContextGrade | None = None
    quality_report: QualityReport | None = None
    rerank_summary: RerankSummary | None = None
    agentic_loop_summary: AgenticLoopSummary | None = None
    judge_summary: JudgeSummary | None = None
    tool_calls: list[ToolCallSummary] = field(default_factory=list)
    trace_delivery_summary: TraceDeliverySummary | None = None
    routing_summary: RoutingSummary | None = None
    budget_summary: BudgetSummary | None = None
