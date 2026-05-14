from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from studio.models import Citation, ModelCallSummary, RetrievedChunk, RunRecord, TraceEvent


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
    )
