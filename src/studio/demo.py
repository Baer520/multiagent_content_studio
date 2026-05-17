from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from studio.config import StudioConfig
from studio.evaluation import run_evaluation_report
from studio.studio import ContentStudio


@dataclass(frozen=True)
class DemoReport:
    collection_name: str
    topic: str
    task_id: str
    ingest: dict[str, object]
    status: dict[str, object]
    exports: dict[str, str]
    evaluation: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def run_local_demo(
    root_dir: str | Path,
    docs_path: str | Path,
    golden_set_path: str | Path,
    collection_name: str = "demo_notes",
    topic: str = "LangGraph Agentic RAG",
) -> DemoReport:
    root = Path(root_dir)
    config = StudioConfig(
        root_dir=root,
        index_dir=root / "data" / "indexes",
        runs_dir=root / "data" / "runs",
        vector_store_backend="local",
        model_provider="local",
        critic_provider="rules",
        graph_mode="mvp",
        trace_mode="metadata_only",
    )
    studio = ContentStudio(config)
    ingest_report = studio.ingest_documents(docs_path, collection_name)
    article_result = studio.create_article(topic, collection_name)
    task_id = str(article_result.task_id)
    status = studio.get_status(task_id)
    markdown = studio.export_article(task_id, "markdown")
    exported_json = studio.export_article(task_id, "json")
    evaluation = run_evaluation_report(studio, golden_set_path, collection_name)
    return DemoReport(
        collection_name=collection_name,
        topic=topic,
        task_id=task_id,
        ingest={
            "indexed_documents": ingest_report.indexed_documents,
            "chunk_count": ingest_report.chunk_count,
            "failed_documents": list(ingest_report.failed_documents),
        },
        status=status,
        exports={
            "markdown": "available" if markdown else "empty",
            "json": "available" if exported_json else "empty",
        },
        evaluation={
            "total_cases": evaluation.total_cases,
            "passed_cases": evaluation.passed_cases,
            "passed": evaluation.passed,
            "recommendations": list(evaluation.recommendations),
        },
    )
