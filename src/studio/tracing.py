from __future__ import annotations

from dataclasses import asdict
from typing import Any

from studio.config import StudioConfig
from studio.models import TraceDeliverySummary, TraceEvent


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
