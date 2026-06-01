from __future__ import annotations

from dataclasses import asdict
from typing import Any

from studio.config import StudioConfig
from studio.models import EvaluationDeliverySummary, TraceDeliverySummary, TraceEvent


class LangSmithTraceSink:
    def __init__(
        self,
        tracing_enabled: bool,
        api_key: str | None,
        project_name: str,
        endpoint: str | None = None,
        client: Any | None = None,
    ):
        self.tracing_enabled = tracing_enabled
        self.api_key = api_key
        self.project_name = project_name
        self.endpoint = endpoint
        self.client = client

    @classmethod
    def from_config(cls, config: StudioConfig) -> "LangSmithTraceSink":
        return cls(
            tracing_enabled=config.langsmith_tracing,
            api_key=config.langsmith_api_key,
            project_name=config.langsmith_project,
            endpoint=config.langsmith_endpoint,
        )

    def deliver(self, task_id: str, events: list[TraceEvent]) -> TraceDeliverySummary:
        if not events:
            return TraceDeliverySummary(
                status="skipped",
                enabled=self.tracing_enabled,
                project=self.project_name,
                error_summary="no trace events to submit",
            )
        if not self.tracing_enabled:
            return TraceDeliverySummary(
                status="skipped",
                enabled=False,
                project=self.project_name,
                error_summary="LANGSMITH_TRACING is disabled",
            )
        if not self.api_key:
            return TraceDeliverySummary(
                status="skipped",
                enabled=True,
                project=self.project_name,
                error_summary="LANGSMITH_API_KEY is not configured",
            )
        try:
            client = self.client or self._build_client()
            for event in events:
                client.create_run(
                    name=f"studio.{event.step}",
                    inputs=_event_inputs(task_id, event),
                    outputs={},
                    run_type="chain",
                    project_name=self.project_name,
                    extra={"metadata": _event_metadata(event)},
                )
            return TraceDeliverySummary(
                status="submitted",
                enabled=True,
                submitted_count=len(events),
                project=self.project_name,
            )
        except Exception as exc:
            return TraceDeliverySummary(
                status="failed",
                enabled=True,
                submitted_count=0,
                project=self.project_name,
                error_summary=str(exc),
            )

    def _build_client(self):
        from langsmith import Client

        return Client(api_key=self.api_key, api_url=self.endpoint)


def _event_inputs(task_id: str, event: TraceEvent) -> dict[str, object]:
    return {
        "task_id": task_id,
        "step": event.step,
    }


def _event_metadata(event: TraceEvent) -> dict[str, object]:
    payload = asdict(event)
    payload.pop("task_id", None)
    return payload


class LangSmithEvaluationSink:
    def __init__(
        self,
        evaluation_enabled: bool,
        api_key: str | None,
        project_name: str,
        dataset_name: str,
        endpoint: str | None = None,
        client: Any | None = None,
    ):
        self.evaluation_enabled = evaluation_enabled
        self.api_key = api_key
        self.project_name = project_name
        self.dataset_name = dataset_name
        self.endpoint = endpoint
        self.client = client

    @classmethod
    def from_config(cls, config: StudioConfig) -> "LangSmithEvaluationSink":
        return cls(
            evaluation_enabled=config.langsmith_evaluation and config.trace_mode == "metadata_only",
            api_key=config.langsmith_api_key,
            project_name=config.langsmith_project,
            dataset_name=config.langsmith_dataset_name,
            endpoint=config.langsmith_endpoint,
        )

    def deliver(self, report: Any) -> EvaluationDeliverySummary:
        if not self.evaluation_enabled:
            return EvaluationDeliverySummary(
                status="skipped",
                enabled=False,
                dataset_name=self.dataset_name,
                project=self.project_name,
                error_summary="LANGSMITH_EVALUATION is disabled or TRACE_MODE is not metadata_only",
            )
        if not self.api_key:
            return EvaluationDeliverySummary(
                status="skipped",
                enabled=True,
                dataset_name=self.dataset_name,
                project=self.project_name,
                error_summary="LANGSMITH_API_KEY is not configured",
            )
        try:
            client = self.client or self._build_client()
            client.create_dataset(
                dataset_name=self.dataset_name,
                description="Metadata-only RAG evaluation report from Agentic RAG Content Studio.",
                metadata=_report_metadata(report),
            )
            for case in getattr(report, "case_results", []):
                client.create_example(
                    inputs={"case_id": case.case_id},
                    outputs={
                        "passed": case.passed,
                        "retrieval_hit": case.retrieval_hit,
                        "citation_accuracy": case.citation_accuracy,
                        "coverage_score": case.coverage_score,
                    },
                    metadata=_case_metadata(case),
                    dataset_name=self.dataset_name,
                )
            return EvaluationDeliverySummary(
                status="submitted",
                enabled=True,
                submitted_count=len(getattr(report, "case_results", [])),
                dataset_name=self.dataset_name,
                project=self.project_name,
            )
        except Exception as exc:
            return EvaluationDeliverySummary(
                status="failed",
                enabled=True,
                submitted_count=0,
                dataset_name=self.dataset_name,
                project=self.project_name,
                error_summary=str(exc),
            )

    def _build_client(self):
        from langsmith import Client

        return Client(api_key=self.api_key, api_url=self.endpoint)


def _report_metadata(report: Any) -> dict[str, object]:
    return {
        "collection_name": report.collection_name,
        "golden_set_path": report.golden_set_path,
        "total_cases": report.total_cases,
        "passed_cases": report.passed_cases,
        "average_coverage": report.average_coverage,
        "average_citation_accuracy": report.average_citation_accuracy,
        "recommendations": list(report.recommendations),
    }


def _case_metadata(case: Any) -> dict[str, object]:
    return {
        "missing_sources": list(case.missing_sources),
        "missing_chunk_ids": list(case.missing_chunk_ids),
        "missing_terms": list(case.missing_terms),
        "rerank_summary": case.rerank_summary,
    }
