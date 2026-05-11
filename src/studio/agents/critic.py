from __future__ import annotations

from studio.models.schemas import QualityScores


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

