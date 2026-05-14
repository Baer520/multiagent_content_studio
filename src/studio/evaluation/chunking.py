from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from studio.config import StudioConfig
from studio.evaluation.golden import GoldenSetReport, run_golden_set
from studio.studio import ContentStudio


@dataclass(frozen=True)
class ChunkingStrategyResult:
    strategy: str
    collection_name: str
    chunk_count: int
    golden_report: GoldenSetReport

    @property
    def score(self) -> float:
        if self.golden_report.total_cases == 0:
            return 0.0
        average_coverage = sum(
            case.coverage_score for case in self.golden_report.case_results
        ) / self.golden_report.total_cases
        average_citation_accuracy = sum(
            case.citation_accuracy for case in self.golden_report.case_results
        ) / self.golden_report.total_cases
        pass_rate = self.golden_report.passed_cases / self.golden_report.total_cases * 100
        return (pass_rate * 0.5) + (average_coverage * 0.3) + (average_citation_accuracy * 0.2)


@dataclass(frozen=True)
class ChunkingComparisonReport:
    total_cases: int
    winner: str
    strategy_results: list[ChunkingStrategyResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compare_chunking_strategies(
    root_dir: str | Path,
    documents_path: str | Path,
    golden_set_path: str | Path,
    collection_prefix: str = "chunking_ab",
    strategies: tuple[str, str] = ("recursive", "semantic"),
) -> ChunkingComparisonReport:
    root = Path(root_dir)
    golden_path = Path(golden_set_path)
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden set does not exist: {golden_path}")
    results: list[ChunkingStrategyResult] = []

    for strategy in strategies:
        collection_name = f"{collection_prefix}_{strategy}"
        studio = ContentStudio(
            StudioConfig(
                root_dir=root,
                index_dir=root / "indexes" / strategy,
                chunking_strategy=strategy,
            )
        )
        ingest_report = studio.ingest_documents(documents_path, collection_name)
        golden_report = run_golden_set(studio, golden_set_path, collection_name)
        results.append(
            ChunkingStrategyResult(
                strategy=strategy,
                collection_name=collection_name,
                chunk_count=ingest_report.chunk_count,
                golden_report=golden_report,
            )
        )

    return ChunkingComparisonReport(
        total_cases=results[0].golden_report.total_cases if results else 0,
        winner=_winner(results),
        strategy_results=results,
    )


def _winner(results: list[ChunkingStrategyResult]) -> str:
    if not results:
        return "tie"
    ranked = sorted(results, key=lambda result: result.score, reverse=True)
    if len(ranked) > 1 and ranked[0].score == ranked[1].score:
        return "tie"
    return ranked[0].strategy
