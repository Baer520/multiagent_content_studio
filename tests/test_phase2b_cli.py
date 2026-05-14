import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.main import main


class Phase2BCliTests(unittest.TestCase):
    def test_create_outputs_task_id_and_status_then_status_and_export_can_read_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates agent workflows.",
                encoding="utf-8",
            )
            (root / ".env").write_text(
                "\n".join(
                    [
                        "VECTOR_STORE_BACKEND=local",
                        "MODEL_PROVIDER=local",
                        "RUNS_DIR=data/runs",
                        "TRACE_MODE=metadata_only",
                        "RERANKER_PROVIDER=none",
                    ]
                ),
                encoding="utf-8",
            )
            previous = Path.cwd()
            try:
                with patch.dict("os.environ", {}, clear=True):
                    with patch("pathlib.Path.cwd", return_value=root):
                        with patch("sys.argv", ["studio", "ingest", "--path", str(docs), "--collection", "notes"]):
                            with contextlib.redirect_stdout(io.StringIO()):
                                main()

                        create_stdout = io.StringIO()
                        with patch(
                            "sys.argv",
                            ["studio", "create", "--topic", "LangGraph", "--collection", "notes"],
                        ):
                            with contextlib.redirect_stdout(create_stdout):
                                main()
                        create_payload = json.loads(create_stdout.getvalue())
                        task_id = create_payload["task_id"]

                        status_stdout = io.StringIO()
                        with patch("sys.argv", ["studio", "status", "--task-id", task_id]):
                            with contextlib.redirect_stdout(status_stdout):
                                main()

                        export_json_stdout = io.StringIO()
                        with patch("sys.argv", ["studio", "export", "--task-id", task_id, "--format", "json"]):
                            with contextlib.redirect_stdout(export_json_stdout):
                                main()

                        export_md_stdout = io.StringIO()
                        with patch(
                            "sys.argv",
                            ["studio", "export", "--task-id", task_id, "--format", "markdown"],
                        ):
                            with contextlib.redirect_stdout(export_md_stdout):
                                main()
            finally:
                # pathlib.Path.cwd is patched above; this assignment documents no process cwd change.
                _ = previous

            self.assertEqual(create_payload["status"], "succeeded")
            self.assertIn("article", create_payload)
            self.assertIn("citation_report", create_payload)
            self.assertIn("context_grade", create_payload)
            self.assertIn("quality_report", create_payload)
            status_payload = json.loads(status_stdout.getvalue())
            self.assertEqual(status_payload["task_id"], task_id)
            self.assertEqual(status_payload["status"], "succeeded")
            self.assertEqual(status_payload["provider"], "local")
            self.assertEqual(status_payload["quality"]["next_action"], "ready")
            self.assertIsNone(status_payload["rerank"])
            export_payload = json.loads(export_json_stdout.getvalue())
            self.assertEqual(export_payload["task_id"], task_id)
            self.assertIn("model_calls", export_payload)
            self.assertIn("quality_report", export_payload)
            self.assertIn("rerank_summary", export_payload)
            self.assertNotIn("api_key", export_json_stdout.getvalue().lower())
            self.assertEqual(export_payload["retrieved_chunks"][0]["content"], "")
            self.assertEqual(
                export_payload["trace_events"][0]["chunk_refs"][0]["source"],
                (docs / "note.md").as_posix(),
            )
            self.assertIn("## Citations", export_md_stdout.getvalue())
            self.assertIn("## Quality", export_md_stdout.getvalue())

    def test_status_missing_task_id_exits_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("RUNS_DIR=data/runs\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    with patch("sys.argv", ["studio", "status", "--task-id", "missing"]):
                        with self.assertRaises(SystemExit):
                            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                                main()

            self.assertIn("Run does not exist", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
