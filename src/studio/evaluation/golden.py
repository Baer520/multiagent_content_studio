from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from studio.studio import ContentStudio


@dataclass(frozen=True)
class GoldenSetReport:
    total_cases: int
    passed_cases: int
    failures: list[str] = field(default_factory=list)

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
    for case in cases:
        result = studio.create_article(str(case["question"]), collection_name)
        sources = {Path(chunk.source).name for chunk in result.retrieved_chunks}
        expected_sources = {Path(source).name for source in case.get("expected_sources", [])}
        content = "\n".join([result.article, *(chunk.content for chunk in result.retrieved_chunks)])
        missing_sources = sorted(expected_sources - sources)
        missing_terms = [
            term
            for term in case.get("must_include_terms", [])
            if str(term).lower() not in content.lower()
        ]
        if missing_sources or missing_terms or not result.citation_passed:
            failures.append(
                f"{case.get('id', '<unknown>')}: "
                f"missing_sources={missing_sources}, "
                f"missing_terms={missing_terms}, "
                f"citation_passed={result.citation_passed}"
            )
    return GoldenSetReport(
        total_cases=len(cases),
        passed_cases=len(cases) - len(failures),
        failures=failures,
    )


def _value_after_colon(line: str) -> str:
    return _strip_quotes(line.split(":", 1)[1].strip())


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value
