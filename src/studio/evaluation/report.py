from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from studio.evaluation.golden import GoldenCaseResult, run_golden_set
from studio.models import EvaluationDeliverySummary

if TYPE_CHECKING:
    from studio.studio import ContentStudio


@dataclass(frozen=True)
class EvaluationCaseResult:
    case_id: str
    retrieval_hit: bool
    citation_accuracy: int
    coverage_score: int
    missing_sources: list[str] = field(default_factory=list)
    missing_chunk_ids: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    quality_summary: dict[str, object] = field(default_factory=dict)
    rerank_summary: dict[str, object] | None = None
    passed: bool = False


@dataclass(frozen=True)
class EvaluationReport:
    collection_name: str
    golden_set_path: str
    total_cases: int
    passed_cases: int
    average_coverage: float
    average_citation_accuracy: float
    failures: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    case_results: list[EvaluationCaseResult] = field(default_factory=list)
    evaluation_delivery_summary: EvaluationDeliverySummary | None = None

    @property
    def passed(self) -> bool:
        return self.total_cases > 0 and self.passed_cases == self.total_cases

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def run_evaluation_report(
    studio: ContentStudio,
    golden_set_path: str | Path,
    collection_name: str,
) -> EvaluationReport:
    golden_path = Path(golden_set_path)
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden set does not exist: {golden_path}")
    golden_report = run_golden_set(studio, golden_set_path, collection_name)
    case_results = [_case_result(case) for case in golden_report.case_results]
    average_coverage = _average([case.coverage_score for case in case_results])
    average_citation_accuracy = _average([case.citation_accuracy for case in case_results])
    report = EvaluationReport(
        collection_name=collection_name,
        golden_set_path=golden_path.as_posix(),
        total_cases=golden_report.total_cases,
        passed_cases=golden_report.passed_cases,
        average_coverage=average_coverage,
        average_citation_accuracy=average_citation_accuracy,
        failures=golden_report.failures,
        recommendations=_recommendations(
            golden_report.failures,
            average_coverage,
            average_citation_accuracy,
        ),
        case_results=case_results,
    )
    deliver = getattr(studio, "deliver_evaluation_report", None)
    config = getattr(studio, "config", None)
    should_deliver = getattr(studio, "evaluation_sink", None) is not None or bool(
        getattr(config, "langsmith_evaluation", False)
    )
    if callable(deliver) and should_deliver:
        summary = deliver(report)
        report = EvaluationReport(
            collection_name=report.collection_name,
            golden_set_path=report.golden_set_path,
            total_cases=report.total_cases,
            passed_cases=report.passed_cases,
            average_coverage=report.average_coverage,
            average_citation_accuracy=report.average_citation_accuracy,
            failures=report.failures,
            recommendations=report.recommendations,
            case_results=report.case_results,
            evaluation_delivery_summary=summary,
        )
    return report


def _case_result(case: GoldenCaseResult) -> EvaluationCaseResult:
    rerank_summary = None
    if case.rerank_provider is not None or case.rerank_fallback_used:
        rerank_summary = {
            "provider": case.rerank_provider,
            "fallback_used": case.rerank_fallback_used,
        }
    return EvaluationCaseResult(
        case_id=case.case_id,
        retrieval_hit=case.retrieval_hit,
        citation_accuracy=case.citation_accuracy,
        coverage_score=case.coverage_score,
        missing_sources=case.missing_sources,
        missing_chunk_ids=case.missing_chunk_ids,
        missing_terms=case.missing_terms,
        quality_summary={
            "citation_accuracy": case.citation_accuracy,
            "coverage_score": case.coverage_score,
            "retrieval_hit": case.retrieval_hit,
        },
        rerank_summary=rerank_summary,
        passed=case.passed,
    )


def _average(values: list[int]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 2)


def _recommendations(
    failures: list[str],
    average_coverage: float,
    average_citation_accuracy: float,
) -> list[str]:
    recommendations: list[str] = []
    if failures:
        recommendations.append("review_failed_cases")
    if average_coverage < 70:
        recommendations.append("improve_retrieval_coverage")
    if average_citation_accuracy < 90:
        recommendations.append("revise_citations")
    if not recommendations:
        recommendations.append("ready")
    return recommendations
