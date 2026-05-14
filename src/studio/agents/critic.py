from __future__ import annotations

from studio.models.schemas import CitationReport, ContextGrade, QualityReport, QualityScores


def basic_quality_scores(citation_passed: bool) -> QualityScores:
    citation_accuracy = 100 if citation_passed else 0
    return QualityScores(
        retrieval_relevance=80,
        context_coverage=70,
        faithfulness=citation_accuracy,
        citation_accuracy=citation_accuracy,
        readability=80,
        overall=78 if citation_passed else 30,
    )


def build_quality_report(
    citation_report: CitationReport,
    context_grade: ContextGrade,
    article: str,
) -> QualityReport:
    citation_accuracy = (
        int(citation_report.valid_citations / citation_report.total_citations * 100)
        if citation_report.total_citations
        else 0
    )
    faithfulness = max(0, citation_accuracy - (len(citation_report.warnings) * 10))
    readability = 80 if len(article.strip()) >= 20 else 50
    overall = int(
        (
            context_grade.relevance_score * 0.2
            + context_grade.coverage_score * 0.25
            + faithfulness * 0.25
            + citation_accuracy * 0.2
            + readability * 0.1
        )
    )
    next_action = _next_action(citation_report, context_grade, overall)
    return QualityReport(
        scores=QualityScores(
            retrieval_relevance=context_grade.relevance_score,
            context_coverage=context_grade.coverage_score,
            faithfulness=faithfulness,
            citation_accuracy=citation_accuracy,
            readability=readability,
            overall=overall,
        ),
        rewrite_required=next_action != "ready",
        next_action=next_action,
        summary=_summary(next_action),
    )


def _next_action(citation_report: CitationReport, context_grade: ContextGrade, overall: int) -> str:
    if context_grade.needs_more_context:
        return "retrieve_more_context"
    if citation_report.issues or not citation_report.passed:
        return "revise_citations"
    if overall < 70:
        return "revise_article"
    return "ready"


def _summary(next_action: str) -> str:
    if next_action == "ready":
        return "Quality checks passed."
    if next_action == "retrieve_more_context":
        return "Retrieved context is insufficient for a grounded article."
    if next_action == "revise_citations":
        return "Citation issues need revision before the article is ready."
    return "Article quality is below the release threshold."
