from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from studio.config import StudioConfig
from studio.graph import run_agentic_graph, run_mvp_graph
from studio.ingestion import load_documents_with_report, split_documents
from studio.llms import ModelRouter
from studio.agents.critic import CriticRouter
from studio.mcp import ToolRegistry
from studio.models.schemas import (
    ArticleResult,
    BudgetSummary,
    CollectionInfo,
    CollectionOperationReport,
    IngestReport,
    RerankSummary,
    RunRecord,
    TraceEvent,
    JudgeSummary,
    NodeRouteSummary,
    RoutingSummary,
    ToolCallSummary,
    TraceDeliverySummary,
)
from studio.retrieval import BgeReranker, Retriever
from studio.runs import LocalRunStore, export_run_markdown
from studio.tracing import LangSmithTraceSink
from studio.tracing import LangSmithEvaluationSink
from studio.routing import load_model_routing_policy
from studio.vectorstores import build_vector_store


class ContentStudio:
    def __init__(
        self,
        config: StudioConfig | None = None,
        tool_registry: ToolRegistry | None = None,
        trace_sink: LangSmithTraceSink | None = None,
        evaluation_sink: LangSmithEvaluationSink | None = None,
    ):
        self.config = config or StudioConfig.default()
        self.store = build_vector_store(self.config)
        self.run_store = LocalRunStore(self.config.runs_dir or (self.config.root_dir / "data" / "runs"))
        self.tool_registry = tool_registry
        self.trace_sink = trace_sink
        self.evaluation_sink = evaluation_sink

    def ingest_documents(self, path: str | Path, collection_name: str) -> IngestReport:
        documents, pdf_reports, failed_documents = load_documents_with_report(path)
        chunks = split_documents(
            documents,
            self.config.chunk_size,
            self.config.chunk_overlap,
            strategy=self.config.chunking_strategy,
        )
        self.store.upsert_documents(collection_name, chunks)
        return IngestReport(
            collection_name=collection_name,
            indexed_documents=len(documents),
            chunk_count=len(chunks),
            failed_documents=failed_documents,
            pdf_reports=pdf_reports,
        )

    def create_article(self, topic: str, collection_name: str) -> ArticleResult:
        retriever = Retriever(
            self.store,
            self.config.default_top_k,
            reranker=_build_reranker(self.config),
            candidate_multiplier=self.config.reranker_candidate_multiplier,
            reranker_top_n=self.config.reranker_top_n or self.config.default_top_k,
        )
        task_id = f"task_{uuid4().hex}"
        router = ModelRouter(self.config)
        critic = CriticRouter(self.config)
        if self.config.graph_mode.lower() == "agentic":
            result = run_agentic_graph(
                topic,
                collection_name,
                retriever,
                router,
                critic,
                max_iterations=self.config.max_retrieval_iterations,
                tool_registry=_build_tool_registry(self.config, self.tool_registry),
            )
        else:
            result = run_mvp_graph(topic, collection_name, retriever, router, critic)
        trace_events = _trace_events(
            task_id=task_id,
            result=result,
            trace_mode=self.config.trace_mode,
        )
        trace_delivery_summary = _deliver_trace_events(
            task_id=task_id,
            events=trace_events,
            config=self.config,
            trace_sink=self.trace_sink,
        )
        routing_summary, budget_summary = _routing_and_budget_summaries(self.config, result)
        result = ArticleResult(
            article=result.article,
            citations=result.citations,
            retrieved_chunks=result.retrieved_chunks,
            citation_passed=result.citation_passed,
            task_id=task_id,
            status="succeeded",
            model_calls=result.model_calls,
            trace_events=trace_events,
            fallback_reason=result.fallback_reason,
            citation_report=result.citation_report,
            context_grade=result.context_grade,
            quality_report=result.quality_report,
            rerank_summary=result.rerank_summary,
            agentic_loop_summary=result.agentic_loop_summary,
            judge_summary=result.judge_summary,
            tool_calls=result.tool_calls,
            trace_delivery_summary=trace_delivery_summary,
            routing_summary=routing_summary,
            budget_summary=budget_summary,
        )
        self.run_store.save(
            RunRecord(
                task_id=task_id,
                status="succeeded",
                topic=topic,
                collection_name=collection_name,
                article=result.article,
                citations=result.citations,
                retrieved_chunks=result.retrieved_chunks,
                model_calls=result.model_calls,
                trace_events=trace_events,
                citation_passed=result.citation_passed,
                fallback_reason=result.fallback_reason,
                created_at=datetime.now(UTC).isoformat(),
                citation_report=result.citation_report,
                context_grade=result.context_grade,
                quality_report=result.quality_report,
                rerank_summary=result.rerank_summary,
                agentic_loop_summary=result.agentic_loop_summary,
                judge_summary=result.judge_summary,
                tool_calls=result.tool_calls,
                trace_delivery_summary=trace_delivery_summary,
                routing_summary=routing_summary,
                budget_summary=budget_summary,
            )
        )
        return result

    def list_collections(self) -> list[CollectionInfo]:
        return self.store.list_collections()

    def drop_collection(self, collection_name: str) -> CollectionOperationReport:
        return self.store.drop_collection(collection_name)

    def reset_collection(self, collection_name: str) -> CollectionOperationReport:
        report = self.store.drop_collection(collection_name)
        return CollectionOperationReport(
            operation="reset",
            collection_name=report.collection_name,
            backend=report.backend,
            succeeded=report.succeeded,
            chunk_count_before=report.chunk_count_before,
            error_summary=report.error_summary,
        )

    def get_status(self, task_id: str) -> dict[str, object]:
        record = self.run_store.load(task_id)
        model_call = record.model_calls[0] if record.model_calls else None
        return {
            "task_id": record.task_id,
            "status": record.status,
            "topic": record.topic,
            "collection_name": record.collection_name,
            "citation_passed": record.citation_passed,
            "provider": model_call.provider if model_call else None,
            "model": model_call.model if model_call else None,
            "fallback_used": model_call.fallback_used if model_call else False,
            "fallback_reason": record.fallback_reason,
            "quality": _quality_summary(record),
            "rerank": _rerank_summary(record.rerank_summary),
            "agentic_loop": _agentic_loop_summary(record.agentic_loop_summary),
            "judge": _judge_summary(record.judge_summary),
            "tools": _tools_summary(record.tool_calls, self.config.mcp_allowed_tools),
            "trace_delivery": _trace_delivery_summary(record.trace_delivery_summary),
            "routing": _routing_summary(record.routing_summary),
            "budget": _budget_summary(record.budget_summary),
            "created_at": record.created_at,
        }

    def export_article(self, task_id: str, format: str = "markdown") -> object:
        record = self.run_store.load(task_id)
        if format == "markdown":
            return export_run_markdown(record)
        if format == "json":
            return asdict(record)
        raise ValueError(f"Unsupported export format: {format}")

    def deliver_evaluation_report(self, report):
        sink = self.evaluation_sink or LangSmithEvaluationSink.from_config(self.config)
        return sink.deliver(report)

    @staticmethod
    def to_dict(
        result: ArticleResult | IngestReport | CollectionInfo | CollectionOperationReport | list[CollectionInfo],
    ) -> object:
        if isinstance(result, list):
            return [asdict(item) for item in result]
        return asdict(result)


def _trace_events(task_id: str, result: ArticleResult, trace_mode: str) -> list[TraceEvent]:
    if trace_mode != "metadata_only":
        return []
    model_call = result.model_calls[0] if result.model_calls else None
    events = [
        TraceEvent(
            task_id=task_id,
            step="write",
            provider=model_call.provider if model_call else None,
            model=model_call.model if model_call else None,
            latency_ms=model_call.latency_ms if model_call else 0,
            retry_count=model_call.retry_count if model_call else 0,
            chunk_refs=[
                {"chunk_id": chunk.chunk_id, "source": chunk.source}
                for chunk in result.retrieved_chunks
            ],
            error_summary=model_call.error_summary if model_call else None,
        )
    ]
    if result.agentic_loop_summary is not None:
        events = [
            TraceEvent(
                task_id=task_id,
                step="plan",
                chunk_refs=[],
            ),
            TraceEvent(
                task_id=task_id,
                step="retrieve",
                chunk_refs=[
                    {"chunk_id": chunk.chunk_id, "source": chunk.source}
                    for chunk in result.retrieved_chunks
                ],
            ),
            TraceEvent(
                task_id=task_id,
                step="grade",
                error_summary=result.agentic_loop_summary.stop_reason,
            ),
            *events,
        ]
    if result.judge_summary is not None:
        events.append(
            TraceEvent(
                task_id=task_id,
                step="judge",
                provider=result.judge_summary.provider,
                model=result.judge_summary.model,
                latency_ms=result.judge_summary.latency_ms,
                retry_count=result.judge_summary.retry_count,
                error_summary=result.judge_summary.error_summary,
            ),
        )
    for tool_call in result.tool_calls:
        events.append(
            TraceEvent(
                task_id=task_id,
                step=f"tool:{tool_call.tool_name}",
                provider="mcp",
                latency_ms=tool_call.latency_ms,
                chunk_refs=[
                    {
                        "chunk_id": str(tool_call.chunk_id or ""),
                        "source": str(tool_call.source or ""),
                    }
                ],
                error_summary=tool_call.error_summary,
            )
        )
    if result.rerank_summary is not None:
        events.insert(
            0,
            TraceEvent(
                task_id=task_id,
                step="rerank",
                provider=result.rerank_summary.provider,
                model=result.rerank_summary.model,
                latency_ms=result.rerank_summary.latency_ms,
                chunk_refs=[
                    {"chunk_id": chunk.chunk_id, "source": chunk.source}
                    for chunk in result.retrieved_chunks
                ],
                error_summary=result.rerank_summary.error_summary,
            ),
        )
    return events


def _quality_summary(record: RunRecord) -> dict[str, object] | None:
    if record.quality_report is None:
        return None
    return {
        "overall": record.quality_report.scores.overall,
        "citation_accuracy": record.quality_report.scores.citation_accuracy,
        "context_coverage": record.quality_report.scores.context_coverage,
        "rewrite_required": record.quality_report.rewrite_required,
        "next_action": record.quality_report.next_action,
        "summary": record.quality_report.summary,
    }


def _build_reranker(config: StudioConfig):
    if config.reranker_provider.lower() == "bge":
        return BgeReranker(config.reranker_model_name)
    return None


def _build_tool_registry(config: StudioConfig, registry: ToolRegistry | None) -> ToolRegistry | None:
    if config.graph_mode.lower() != "agentic":
        return None
    if config.mcp_tools_mode.lower() not in {"metadata_only", "server_metadata_only"}:
        return None
    return registry or ToolRegistry.from_config(config)


def _deliver_trace_events(
    task_id: str,
    events: list[TraceEvent],
    config: StudioConfig,
    trace_sink: LangSmithTraceSink | None,
) -> TraceDeliverySummary:
    sink = trace_sink or LangSmithTraceSink.from_config(config)
    return sink.deliver(task_id, events)


def _routing_and_budget_summaries(config: StudioConfig, result: ArticleResult) -> tuple[RoutingSummary, BudgetSummary]:
    max_budget = 0.0
    routes: list[NodeRouteSummary] = []
    if config.model_routing_mode.lower() == "node":
        policy = load_model_routing_policy(config.model_routing_config or "config/models.yaml")
        max_budget = policy.max_budget_usd
        for node_name in ("query_planner", "context_grader"):
            node = policy.node(node_name)
            if node is not None:
                routes.append(
                    NodeRouteSummary(
                        node=node_name,
                        provider=node.provider,
                        model=node.primary_model,
                    )
                )
    model_call = result.model_calls[0] if result.model_calls else None
    if model_call is not None:
        routes.append(
            NodeRouteSummary(
                node="grounded_writer",
                provider=model_call.provider,
                model=model_call.model,
                fallback_used=model_call.fallback_used,
                error_summary=model_call.error_summary,
            )
        )
    if result.judge_summary is not None:
        routes.append(
            NodeRouteSummary(
                node="critic",
                provider=result.judge_summary.provider,
                model=result.judge_summary.model,
                fallback_used=result.judge_summary.fallback_used,
                error_summary=result.judge_summary.error_summary,
            )
        )
    fallback_count = sum(1 for route in routes if route.fallback_used)
    return RoutingSummary(mode=config.model_routing_mode, routes=routes), BudgetSummary(
        max_budget_usd=max_budget,
        estimated_cost_usd=0.0,
        within_budget=True,
        provider_count=len({route.provider for route in routes if route.provider}),
        fallback_count=fallback_count,
    )


def _rerank_summary(summary: RerankSummary | None) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        "provider": summary.provider,
        "model": summary.model,
        "candidate_count": summary.candidate_count,
        "returned_count": summary.returned_count,
        "latency_ms": summary.latency_ms,
        "fallback_used": summary.fallback_used,
        "error_summary": summary.error_summary,
    }


def _agentic_loop_summary(summary) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        "iterations": summary.iterations,
        "query_count": summary.query_count,
        "retrieved_count": summary.retrieved_count,
        "needs_more_retrieval": summary.needs_more_retrieval,
        "stop_reason": summary.stop_reason,
        "route_decisions": summary.route_decisions,
    }


def _judge_summary(summary: JudgeSummary | None) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        "provider": summary.provider,
        "model": summary.model,
        "latency_ms": summary.latency_ms,
        "retry_count": summary.retry_count,
        "fallback_used": summary.fallback_used,
        "error_summary": summary.error_summary,
    }


def _tools_summary(tool_calls: list[ToolCallSummary], allowed_tools: list[str] | None = None) -> dict[str, object]:
    return {
        "tool_call_count": len(tool_calls),
        "failed_count": sum(1 for call in tool_calls if call.status != "succeeded"),
        "denied_count": sum(1 for call in tool_calls if call.status == "denied"),
        "tool_names": sorted({call.tool_name for call in tool_calls}),
        "allowed_tools": list(allowed_tools or []),
    }


def _trace_delivery_summary(summary: TraceDeliverySummary | None) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        "status": summary.status,
        "enabled": summary.enabled,
        "submitted_count": summary.submitted_count,
        "project": summary.project,
        "error_summary": summary.error_summary,
    }


def _routing_summary(summary: RoutingSummary | None) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        "mode": summary.mode,
        "routes": [
            {
                "node": route.node,
                "provider": route.provider,
                "model": route.model,
                "fallback_used": route.fallback_used,
                "error_summary": route.error_summary,
            }
            for route in summary.routes
        ],
    }


def _budget_summary(summary: BudgetSummary | None) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        "max_budget_usd": summary.max_budget_usd,
        "estimated_cost_usd": summary.estimated_cost_usd,
        "within_budget": summary.within_budget,
        "provider_count": summary.provider_count,
        "fallback_count": summary.fallback_count,
    }
