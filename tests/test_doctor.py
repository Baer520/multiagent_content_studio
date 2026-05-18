import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import ModelProviderConfig, StudioConfig
from studio.doctor import build_doctor_report
from studio.main import main


class DoctorTests(unittest.TestCase):
    def test_default_local_configuration_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = StudioConfig(
                root_dir=root,
                index_dir=root / "data" / "indexes",
                runs_dir=root / "data" / "runs",
            )

            report = build_doctor_report(config)

            self.assertEqual(report.status, "ok")
            self.assertFalse([finding for finding in report.findings if finding.severity == "error"])
            self.assertIn("local", report.summary)

    def test_milvus_configuration_reports_missing_required_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = StudioConfig(
                root_dir=root,
                index_dir=root / "data" / "indexes",
                runs_dir=root / "data" / "runs",
                vector_store_backend="milvus",
            )

            report = build_doctor_report(config)

            self.assertEqual(report.status, "error")
            self.assertIn("missing_milvus_uri", {finding.code for finding in report.findings})
            self.assertIn("missing_embedding_model", {finding.code for finding in report.findings})
            self.assertIn("missing_embedding_dimension", {finding.code for finding in report.findings})

    def test_real_writer_provider_reports_missing_key_without_leaking_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = StudioConfig(
                root_dir=root,
                index_dir=root / "data" / "indexes",
                runs_dir=root / "data" / "runs",
                model_provider="deepseek",
                deepseek_model_name="deepseek-chat",
                model_providers={
                    "deepseek": ModelProviderConfig(
                        base_url="https://api.deepseek.example/v1",
                        api_key=None,
                    ),
                },
            )

            payload = report_to_json(build_doctor_report(config))

            self.assertIn("missing_model_api_key", payload)
            self.assertNotIn("deepseek-secret", payload)
            self.assertNotIn("api.deepseek.example", payload)

    def test_doctor_cli_outputs_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous_cwd = Path.cwd()
            stdout = io.StringIO()
            try:
                with patch("pathlib.Path.cwd", return_value=root):
                    with contextlib.redirect_stdout(stdout):
                        with patch("sys.argv", ["studio", "doctor"]):
                            main()
            finally:
                _ = previous_cwd

            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["status"], "ok")
            self.assertIn("checks", payload)


def report_to_json(report) -> str:
    return json.dumps(report.to_dict(), ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
