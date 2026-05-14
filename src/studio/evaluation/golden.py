from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from studio.studio import ContentStudio


@dataclass(frozen=True)
class GoldenCaseResult:
    case_id: str
    retrieval_hit: bool
    citation_accuracy: int
    coverage_score: int
    missing_sources: list[str] = field(default_factory=list)
    missing_chunk_ids: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    rerank_provider: str | None = None
    rerank_fallback_used: bool = False
    passed: bool = False


@dataclass(frozen=True)
class GoldenSetReport:
    total_cases: int
    passed_cases: int
    failures: list[str] = field(default_factory=list)
    case_results: list[GoldenCaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.total_cases > 0 and self.passed_cases == self.total_cases


def load_golden_set(path: str | Path) -> list[dict[str, object]]:
    """Load the tiny Phase 1 golden-set YAML shape without adding a YAML dependency."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    cases: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    current_list_key: str | None = None

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped == "cases:":
            continue
        if stripped.startswith("- id:"):
            if current:
                cases.append(current)
            current = {"id": _value_after_colon(stripped)}
            current_list_key = None
            continue
        if current is None:
            continue
        if stripped.startswith("- "):
            if current_list_key:
                current.setdefault(current_list_key, []).append(_strip_quotes(stripped[2:].strip()))
            continue
        if ":" in stripped:
            key, value = stripped.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value:
                current[key] = _strip_quotes(value)
                current_list_key = None
            else:
                current[key] = []
                current_list_key = key

    if current:
        cases.append(current)
    return cases


def run_golden_set(
    studio: ContentStudio,
    golden_set_path: str | Path,
    collection_name: str,
) -> GoldenSetReport:
    cases = load_golden_set(golden_set_path)
    failures: list[str] = []
    case_results: list[GoldenCaseResult] = []
    for case in cases:
        result = studio.create_article(str(case["question"]), collection_name)
        sources = {Path(chunk.source).name for chunk in result.retrieved_chunks}
        expected_sources = {Path(source).name for source in case.get("expected_sources", [])}
        chunk_ids = {chunk.chunk_id for chunk in result.retrieved_chunks}
        expected_chunk_ids = set(case.get("expected_chunk_ids", []))
        content = "\n".join([result.article, *(chunk.content for chunk in result.retrieved_chunks)])
        missing_sources = sorted(expected_sources - sources)
        missing_chunk_ids = sorted(expected_chunk_ids - chunk_ids)
        expected_terms = list(case.get("expected_coverage_points", []) or case.get("must_include_terms", []))
        missing_terms = [
            term
            for term in expected_terms
            if str(term).lower() not in content.lower()
        ]
        citation_accuracy = (
            result.quality_report.scores.citation_accuracy
            if result.quality_report
            else (100 if result.citation_passed else 0)
        )
        coverage_score = result.context_grade.coverage_score if result.context_grade else 0
        case_passed = not missing_sources and not missing_chunk_ids and not missing_terms and result.citation_passed
        case_results.append(
            GoldenCaseResult(
                case_id=str(case.get("id", "<unknown>")),
                retrieval_hit=not missing_sources and not missing_chunk_ids,
                citation_accuracy=citation_accuracy,
                coverage_score=coverage_score,
                missing_sources=missing_sources,
                missing_chunk_ids=missing_chunk_ids,
                missing_terms=[str(term) for term in missing_terms],
                rerank_provider=result.rerank_summary.provider if result.rerank_summary else None,
                rerank_fallback_used=(
                    result.rerank_summary.fallback_used if result.rerank_summary else False
                ),
                passed=case_passed,
            )
        )
        if not case_passed:
            failures.append(
                f"{case.get('id', '<unknown>')}: "
                f"missing_sources={missing_sources}, "
                f"missing_chunk_ids={missing_chunk_ids}, "
                f"missing_terms={missing_terms}, "
                f"citation_passed={result.citation_passed}"
            )
    return GoldenSetReport(
        total_cases=len(cases),
        passed_cases=len(cases) - len(failures),
        failures=failures,
        case_results=case_results,
    )


def _value_after_colon(line: str) -> str:
    return _strip_quotes(line.split(":", 1)[1].strip())


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value
