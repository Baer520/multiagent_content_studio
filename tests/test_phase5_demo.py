import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.demo import run_local_demo
from studio.main import main


def _write_demo_files(root: Path) -> tuple[Path, Path]:
    docs = root / "docs"
    docs.mkdir()
    (docs / "note.md").write_text(
        "# LangGraph\n\nLangGraph coordinates stateful agent workflows with citations.",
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
    return docs, golden


class Phase5DemoTests(unittest.TestCase):
    def test_real_service_acceptance_guide_documents_demo_and_milvus(self):
        guide = Path("docs/real_service_acceptance.md")

        text = guide.read_text(encoding="utf-8")

        self.assertIn("studio.main demo", text)
        self.assertIn("smoke-milvus", text)
        self.assertIn("LANGSMITH_EVALUATION", text)
        self.assertNotIn("DEEPSEEK_API_KEY=secret", text)

    def test_run_local_demo_returns_end_to_end_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, golden = _write_demo_files(root)

            report = run_local_demo(
                root_dir=root,
                docs_path=docs,
                golden_set_path=golden,
                collection_name="demo_notes",
                topic="LangGraph workflows",
            )

            self.assertEqual(report.collection_name, "demo_notes")
            self.assertEqual(report.ingest["chunk_count"], 1)
            self.assertTrue(str(report.task_id).startswith("task_"))
            self.assertEqual(report.status["status"], "succeeded")
            self.assertEqual(report.exports["markdown"], "available")
            self.assertEqual(report.exports["json"], "available")
            self.assertEqual(report.evaluation["total_cases"], 1)
            self.assertNotIn("LangGraph coordinates", json.dumps(report.to_dict(), ensure_ascii=False))

    def test_demo_cli_outputs_json_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, golden = _write_demo_files(root)
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    with patch(
                        "sys.argv",
                        [
                            "studio",
                            "demo",
                            "--path",
                            docs.as_posix(),
                            "--golden-set",
                            golden.as_posix(),
                            "--collection",
                            "demo_notes",
                            "--topic",
                            "LangGraph workflows",
                        ],
                    ):
                        main()
            finally:
                os.chdir(previous_cwd)

            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["collection_name"], "demo_notes")
            self.assertEqual(payload["status"]["status"], "succeeded")
            self.assertEqual(payload["evaluation"]["total_cases"], 1)


if __name__ == "__main__":
    unittest.main()
