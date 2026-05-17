import json
import tempfile
import unittest
from pathlib import Path

from studio.config import StudioConfig
from studio.evaluation.report import EvaluationCaseResult, EvaluationReport, run_evaluation_report
from studio.studio import ContentStudio
from studio.tracing import LangSmithEvaluationSink


class FakeLangSmithEvaluationClient:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.datasets = []
        self.examples = []

    def create_dataset(self, dataset_name: str, **kwargs):
        if self.fail:
            raise RuntimeError("dataset unavailable")
        self.datasets.append({"dataset_name": dataset_name, **kwargs})
        return {"id": "dataset_1", "name": dataset_name}

    def create_example(self, **kwargs):
        if self.fail:
            raise RuntimeError("example unavailable")
        self.examples.append(kwargs)


def _report() -> EvaluationReport:
    return EvaluationReport(
        collection_name="notes",
        golden_set_path="examples/golden_set.yaml",
        total_cases=1,
        passed_cases=1,
        average_coverage=90.0,
        average_citation_accuracy=100.0,
        recommendations=["ready"],
        case_results=[
            EvaluationCaseResult(
                case_id="case_1",
                retrieval_hit=True,
                citation_accuracy=100,
                coverage_score=90,
                quality_summary={"retrieval_hit": True},
                passed=True,
            )
        ],
    )


class Phase4ILangSmithEvaluationTests(unittest.TestCase):
    def test_evaluation_disabled_skips_without_client_call(self):
        client = FakeLangSmithEvaluationClient()
        sink = LangSmithEvaluationSink(
            evaluation_enabled=False,
            api_key="secret",
            project_name="project",
            dataset_name="dataset",
            client=client,
        )

        summary = sink.deliver(_report())

        self.assertEqual(summary.status, "skipped")
        self.assertEqual(summary.submitted_count, 0)
        self.assertEqual(client.datasets, [])
        self.assertEqual(client.examples, [])

    def test_missing_api_key_skips_with_clear_reason(self):
        sink = LangSmithEvaluationSink(
            evaluation_enabled=True,
            api_key=None,
            project_name="project",
            dataset_name="dataset",
            client=FakeLangSmithEvaluationClient(),
        )

        summary = sink.deliver(_report())

        self.assertEqual(summary.status, "skipped")
        self.assertIn("LANGSMITH_API_KEY", summary.error_summary)

    def test_metadata_only_evaluation_payload_excludes_sensitive_content(self):
        client = FakeLangSmithEvaluationClient()
        sink = LangSmithEvaluationSink(
            evaluation_enabled=True,
            api_key="secret-key",
            project_name="project",
            dataset_name="dataset",
            client=client,
        )

        summary = sink.deliver(_report())
        payload = json.dumps({"datasets": client.datasets, "examples": client.examples}, ensure_ascii=False)

        self.assertEqual(summary.status, "submitted")
        self.assertEqual(summary.submitted_count, 1)
        self.assertEqual(client.datasets[0]["dataset_name"], "dataset")
        self.assertEqual(client.examples[0]["inputs"]["case_id"], "case_1")
        self.assertNotIn("secret-key", payload)
        self.assertNotIn("raw chunk", payload.lower())
        self.assertNotIn("prompt", payload.lower())
        self.assertNotIn("evidence_text", payload)

    def test_evaluation_report_persists_delivery_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            golden = root / "golden.yaml"
            golden.write_text(
                "\n".join(
                    [
                        "cases:",
                        "  - id: langgraph",
                        "    question: \"What does LangGraph coordinate?\"",
                        "    expected_sources:",
                        "      - note.md",
                        "    must_include_terms:",
                        "      - LangGraph",
                    ]
                ),
                encoding="utf-8",
            )
            client = FakeLangSmithEvaluationClient()
            sink = LangSmithEvaluationSink(
                evaluation_enabled=True,
                api_key="secret",
                project_name="project",
                dataset_name="dataset",
                client=client,
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    runs_dir=root / "runs",
                    trace_mode="metadata_only",
                    langsmith_evaluation=True,
                    langsmith_api_key="secret",
                    langsmith_dataset_name="dataset",
                ),
                evaluation_sink=sink,
            )
            studio.ingest_documents(docs, "notes")

            report = run_evaluation_report(studio, golden, "notes")

            self.assertEqual(report.evaluation_delivery_summary.status, "submitted")
            self.assertEqual(report.evaluation_delivery_summary.submitted_count, 1)
            self.assertEqual(len(client.examples), 1)
            self.assertNotIn("LangGraph coordinates", json.dumps(report.to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
