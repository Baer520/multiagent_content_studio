import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import StudioConfig
from studio.evaluation.report import run_evaluation_report
from studio.main import main
from studio.studio import ContentStudio


def _build_fixture(root: Path) -> tuple[Path, Path]:
    docs = root / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text(
        "# LangGraph\n\n"
        "LangGraph coordinates stateful agent workflows.\n\n"
        "Milvus stores vector embeddings and metadata for retrieval.",
        encoding="utf-8",
    )
    golden_path = root / "golden_set.yaml"
    golden_path.write_text(
        """cases:
  - id: langgraph
    question: "What coordinates stateful workflows?"
    expected_sources:
      - "notes.md"
    expected_coverage_points:
      - "LangGraph"
  - id: missing
    question: "What handles browser automation?"
    expected_sources:
      - "missing.md"
    expected_chunk_ids:
      - "missing_0_0"
    expected_coverage_points:
      - "browser"
""",
        encoding="utf-8",
    )
    return docs, golden_path


class EvaluationReportTests(unittest.TestCase):
    def test_run_evaluation_report_summarizes_golden_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, golden_path = _build_fixture(root)
            studio = ContentStudio(StudioConfig(root_dir=root, index_dir=root / "indexes"))
            studio.ingest_documents(docs, "notes")

            report = run_evaluation_report(studio, golden_path, "notes")
            payload = report.to_dict()

            self.assertEqual(payload["collection_name"], "notes")
            self.assertEqual(payload["total_cases"], 2)
            self.assertEqual(payload["passed_cases"], 1)
            self.assertEqual(len(payload["case_results"]), 2)
            self.assertGreater(payload["average_citation_accuracy"], 0)
            self.assertIn("review_failed_cases", payload["recommendations"])
            failed_case = payload["case_results"][1]
            self.assertEqual(failed_case["missing_sources"], ["missing.md"])
            self.assertEqual(failed_case["missing_chunk_ids"], ["missing_0_0"])
            self.assertNotIn("content", json.dumps(payload).lower())
            self.assertNotIn("api_key", json.dumps(payload).lower())

    def test_cli_evaluate_outputs_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, golden_path = _build_fixture(root)
            (root / ".env").write_text("VECTOR_STORE_BACKEND=local\nMODEL_PROVIDER=local\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    with patch("sys.argv", ["studio", "ingest", "--path", str(docs), "--collection", "notes"]):
                        with contextlib.redirect_stdout(io.StringIO()):
                            main()

                    stdout = io.StringIO()
                    with patch(
                        "sys.argv",
                        [
                            "studio",
                            "evaluate",
                            "--golden-set",
                            str(golden_path),
                            "--collection",
                            "notes",
                        ],
                    ):
                        with contextlib.redirect_stdout(stdout):
                            main()

            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["collection_name"], "notes")
            self.assertEqual(payload["total_cases"], 2)
            self.assertIn("average_coverage", payload)

    def test_cli_evaluate_chunking_outputs_recursive_and_semantic_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, golden_path = _build_fixture(root)
            (root / ".env").write_text("VECTOR_STORE_BACKEND=local\nMODEL_PROVIDER=local\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    stdout = io.StringIO()
                    with patch(
                        "sys.argv",
                        [
                            "studio",
                            "evaluate-chunking",
                            "--path",
                            str(docs),
                            "--golden-set",
                            str(golden_path),
                            "--collection-prefix",
                            "chunking",
                        ],
                    ):
                        with contextlib.redirect_stdout(stdout):
                            main()

            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["total_cases"], 2)
            self.assertEqual(
                {result["strategy"] for result in payload["strategy_results"]},
                {"recursive", "semantic"},
            )
            self.assertIn(payload["winner"], {"recursive", "semantic", "tie"})

    def test_cli_evaluate_missing_collection_exits_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, golden_path = _build_fixture(root)
            (root / ".env").write_text("VECTOR_STORE_BACKEND=local\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    with patch(
                        "sys.argv",
                        [
                            "studio",
                            "evaluate",
                            "--golden-set",
                            str(golden_path),
                            "--collection",
                            "missing",
                        ],
                    ):
                        with self.assertRaises(SystemExit):
                            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                                main()

            self.assertIn("Collection does not exist", stderr.getvalue())

    def test_cli_evaluate_missing_golden_set_exits_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("VECTOR_STORE_BACKEND=local\n", encoding="utf-8")
            missing_path = root / "missing_golden_set.yaml"
            with patch.dict("os.environ", {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    with patch(
                        "sys.argv",
                        [
                            "studio",
                            "evaluate",
                            "--golden-set",
                            str(missing_path),
                            "--collection",
                            "notes",
                        ],
                    ):
                        with self.assertRaises(SystemExit):
                            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                                main()

            self.assertIn("Golden set does not exist", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
