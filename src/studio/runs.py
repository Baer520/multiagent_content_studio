from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from studio.models import (
    Citation,
    CitationIssue,
    CitationReport,
    ContextGrade,
    JudgeSummary,
    ModelCallSummary,
    QualityReport,
    QualityScores,
    RetrievedChunk,
    RerankSummary,
    RunRecord,
    TraceEvent,
    TraceDeliverySummary,
    AgenticLoopSummary,
    BudgetSummary,
    ToolCallSummary,
    NodeRouteSummary,
    RoutingSummary,
)


class LocalRunStore:
    def __init__(self, runs_dir: str | Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def save(self, record: RunRecord) -> None:
        sanitized = _sanitize_run(record)
        self._path(record.task_id).write_text(
            json.dumps(asdict(sanitized), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, task_id: str) -> RunRecord:
        path = self._path(task_id)
        if not path.exists():
            raise FileNotFoundError(f"Run does not exist: {task_id}")
        return _run_from_dict(json.loads(path.read_text(encoding="utf-8")))

    def _path(self, task_id: str) -> Path:
        safe = "".join(char if char.isalnum() or char in "_-" else "_" for char in task_id)
        return self.runs_dir / f"{safe}.json"


def export_run_markdown(record: RunRecord) -> str:
    lines = [record.article.rstrip(), "", "## Citations"]
    if not record.citations:
        lines.append("- No citations recorded.")
    for citation in record.citations:
        lines.append(f"- [{citation.citation_id}] {citation.source} / {citation.chunk_id}")
        lines.append(f"  - Claim: {citation.claim}")
        lines.append(f"  - Evidence: {citation.evidence_text}")
    if record.quality_report is not None:
        lines.extend(
            [
                "",
                "## Quality",
                f"- Overall: {record.quality_report.scores.overall}",
                f"- Citation accuracy: {record.quality_report.scores.citation_accuracy}",
                f"- Context coverage: {record.quality_report.scores.context_coverage}",
                f"- Next action: {record.quality_report.next_action}",
                f"- Summary: {record.quality_report.summary}",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _sanitize_run(record: RunRecord) -> RunRecord:
    return RunRecord(
        task_id=record.task_id,
        status=record.status,
        topic=record.topic,
        collection_name=record.collection_name,
        article=record.article,
        citations=record.citations,
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                content="",
                score=chunk.score,
                metadata=dict(chunk.metadata),
                source=chunk.source,
            )
            for chunk in record.retrieved_chunks
        ],
        model_calls=record.model_calls,
        trace_events=record.trace_events,
        citation_passed=record.citation_passed,
        fallback_reason=record.fallback_reason,
        created_at=record.created_at,
        citation_report=record.citation_report,
        context_grade=record.context_grade,
        quality_report=record.quality_report,
        rerank_summary=record.rerank_summary,
        agentic_loop_summary=record.agentic_loop_summary,
        judge_summary=record.judge_summary,
        tool_calls=record.tool_calls,
        trace_delivery_summary=record.trace_delivery_summary,
        routing_summary=record.routing_summary,
        budget_summary=record.budget_summary,
    )


def _run_from_dict(data: dict[str, object]) -> RunRecord:
    return RunRecord(
        task_id=str(data["task_id"]),
        status=str(data["status"]),
        topic=str(data["topic"]),
        collection_name=str(data["collection_name"]),
        article=str(data["article"]),
        citations=[Citation(**item) for item in data.get("citations", [])],
        retrieved_chunks=[RetrievedChunk(**item) for item in data.get("retrieved_chunks", [])],
        model_calls=[ModelCallSummary(**item) for item in data.get("model_calls", [])],
        trace_events=[TraceEvent(**item) for item in data.get("trace_events", [])],
        citation_passed=bool(data["citation_passed"]),
        fallback_reason=data.get("fallback_reason"),
        created_at=data.get("created_at"),
        citation_report=_citation_report_from_dict(data.get("citation_report")),
        context_grade=_context_grade_from_dict(data.get("context_grade")),
        quality_report=_quality_report_from_dict(data.get("quality_report")),
        rerank_summary=_rerank_summary_from_dict(data.get("rerank_summary")),
        agentic_loop_summary=_agentic_loop_summary_from_dict(data.get("agentic_loop_summary")),
        judge_summary=_judge_summary_from_dict(data.get("judge_summary")),
        tool_calls=[ToolCallSummary(**item) for item in data.get("tool_calls", [])],
        trace_delivery_summary=_trace_delivery_summary_from_dict(data.get("trace_delivery_summary")),
        routing_summary=_routing_summary_from_dict(data.get("routing_summary")),
        budget_summary=_budget_summary_from_dict(data.get("budget_summary")),
    )


def _citation_report_from_dict(data: object) -> CitationReport | None:
    if not isinstance(data, dict):
        return None
    return CitationReport(
        passed=bool(data["passed"]),
        total_citations=int(data["total_citations"]),
        valid_citations=int(data["valid_citations"]),
        issues=[CitationIssue(**item) for item in data.get("issues", [])],
        warnings=[CitationIssue(**item) for item in data.get("warnings", [])],
    )


def _context_grade_from_dict(data: object) -> ContextGrade | None:
    if not isinstance(data, dict):
        return None
    return ContextGrade(
        relevance_score=int(data["relevance_score"]),
        coverage_score=int(data["coverage_score"]),
        source_coverage=int(data["source_coverage"]),
        missing_terms=list(data.get("missing_terms", [])),
        needs_more_context=bool(data.get("needs_more_context", False)),
    )


def _quality_report_from_dict(data: object) -> QualityReport | None:
    if not isinstance(data, dict):
        return None
    return QualityReport(
        scores=QualityScores(**data["scores"]),
        rewrite_required=bool(data["rewrite_required"]),
        next_action=str(data["next_action"]),
        summary=str(data["summary"]),
    )


def _rerank_summary_from_dict(data: object) -> RerankSummary | None:
    if not isinstance(data, dict):
        return None
    return RerankSummary(
        provider=str(data["provider"]),
        model=data.get("model"),
        candidate_count=int(data["candidate_count"]),
        returned_count=int(data["returned_count"]),
        latency_ms=int(data.get("latency_ms", 0)),
        fallback_used=bool(data.get("fallback_used", False)),
        error_summary=data.get("error_summary"),
    )


def _agentic_loop_summary_from_dict(data: object) -> AgenticLoopSummary | None:
    if not isinstance(data, dict):
        return None
    return AgenticLoopSummary(
        iterations=int(data["iterations"]),
        query_count=int(data["query_count"]),
        retrieved_count=int(data["retrieved_count"]),
        needs_more_retrieval=bool(data["needs_more_retrieval"]),
        stop_reason=str(data["stop_reason"]),
        route_decisions=list(data.get("route_decisions", [])),
    )


def _judge_summary_from_dict(data: object) -> JudgeSummary | None:
    if not isinstance(data, dict):
        return None
    return JudgeSummary(
        provider=str(data["provider"]),
        model=data.get("model"),
        latency_ms=int(data.get("latency_ms", 0)),
        retry_count=int(data.get("retry_count", 0)),
        fallback_used=bool(data.get("fallback_used", False)),
        error_summary=data.get("error_summary"),
    )


def _trace_delivery_summary_from_dict(data: object) -> TraceDeliverySummary | None:
    if not isinstance(data, dict):
        return None
    return TraceDeliverySummary(
        status=str(data["status"]),
        enabled=bool(data.get("enabled", False)),
        submitted_count=int(data.get("submitted_count", 0)),
        project=data.get("project"),
        error_summary=data.get("error_summary"),
    )


def _routing_summary_from_dict(data: object) -> RoutingSummary | None:
    if not isinstance(data, dict):
        return None
    return RoutingSummary(
        mode=str(data["mode"]),
        routes=[NodeRouteSummary(**item) for item in data.get("routes", [])],
    )


def _budget_summary_from_dict(data: object) -> BudgetSummary | None:
    if not isinstance(data, dict):
        return None
    return BudgetSummary(
        max_budget_usd=float(data["max_budget_usd"]),
        estimated_cost_usd=float(data.get("estimated_cost_usd", 0.0)),
        within_budget=bool(data.get("within_budget", True)),
        provider_count=int(data.get("provider_count", 0)),
        fallback_count=int(data.get("fallback_count", 0)),
    )
