import contextlib
import io
import json
import socket
import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from studio.web.main import create_app, main as web_main


def _write_demo_files(root: Path) -> tuple[Path, Path]:
    docs = root / "docs"
    docs.mkdir()
    (docs / "rag.md").write_text(
        "# Agentic RAG\n\nAgentic RAG combines retrieval, citations, quality checks, and evaluation.",
        encoding="utf-8",
    )
    golden = root / "golden.yaml"
    golden.write_text(
        "\n".join(
            [
                "cases:",
                "  - id: rag",
                "    question: \"What does Agentic RAG combine?\"",
                "    expected_sources:",
                "      - rag.md",
                "    must_include_terms:",
                "      - RAG",
                "      - citations",
            ]
        ),
        encoding="utf-8",
    )
    return docs, golden


class WebApiTests(unittest.TestCase):
    def setUp(self):
        self._env_patch = patch.dict(os.environ, {}, clear=True)
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()

    def test_health_release_and_doctor_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(root_dir=Path(tmp))
            client = TestClient(app)

            health = client.get("/api/health")
            release = client.get("/api/release-info")
            doctor = client.get("/api/doctor")

            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")
            self.assertEqual(release.status_code, 200)
            self.assertIn("version", release.json())
            self.assertEqual(doctor.status_code, 200)
            self.assertEqual(doctor.json()["status"], "ok")

    def test_web_demo_defaults_to_safe_local_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(root_dir=Path(tmp))
            client = TestClient(app)

            health = client.get("/api/health").json()

            self.assertTrue(health["safe_mode"])
            self.assertEqual(health["active_modes"]["model_provider"], "local")

    def test_web_demo_can_use_dotenv_when_safe_mode_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "\n".join(
                    [
                        "WEB_DEMO_SAFE_MODE=false",
                        "MODEL_PROVIDER=deepseek",
                        "DEEPSEEK_MODEL_NAME=deepseek-chat",
                        "DEEPSEEK_BASE_URL=https://deepseek.example/v1",
                        "DEEPSEEK_API_KEY=test-key",
                    ]
                ),
                encoding="utf-8",
            )
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                app = create_app(root_dir=root)
                client = TestClient(app)
                health = client.get("/api/health").json()
                doctor = client.get("/api/doctor").json()
            finally:
                os.chdir(previous_cwd)

            self.assertFalse(health["safe_mode"])
            self.assertEqual(health["active_modes"]["model_provider"], "deepseek")
            self.assertEqual(doctor["status"], "ok")

    def test_demo_endpoint_returns_metadata_only_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, golden = _write_demo_files(root)
            client = TestClient(create_app(root_dir=root))

            response = client.post(
                "/api/demo",
                json={
                    "path": str(docs),
                    "golden_set": str(golden),
                    "collection": "portfolio_demo",
                    "topic": "Agentic RAG",
                },
            )

            payload = response.json()
            serialized = json.dumps(payload, ensure_ascii=False)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(payload["collection_name"], "portfolio_demo")
            self.assertEqual(payload["status"]["status"], "succeeded")
            self.assertEqual(payload["exports"]["markdown"], "available")
            self.assertNotIn("combines retrieval", serialized)

    def test_create_status_export_and_missing_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs, _golden = _write_demo_files(root)
            client = TestClient(create_app(root_dir=root))

            ingest = client.post(
                "/api/ingest",
                json={"path": str(docs), "collection": "portfolio_notes"},
            )
            created = client.post(
                "/api/create",
                json={"topic": "Agentic RAG", "collection": "portfolio_notes"},
            )
            task_id = created.json()["task_id"]
            status = client.get(f"/api/status/{task_id}")
            exported = client.get(f"/api/export/{task_id}", params={"format": "json"})
            missing = client.get("/api/status/task_missing")

            self.assertEqual(ingest.status_code, 200)
            self.assertEqual(created.status_code, 200)
            self.assertEqual(status.status_code, 200)
            self.assertEqual(status.json()["status"], "succeeded")
            self.assertEqual(exported.status_code, 200)
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(missing.json()["detail"], "Task not found")

    def test_index_page_serves_portfolio_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(root_dir=Path(tmp)))

            response = client.get("/")

            self.assertEqual(response.status_code, 200)
            self.assertIn("Agentic RAG Content Studio", response.text)
            self.assertIn("/api/demo", response.text)
            self.assertIn("/api/ingest", response.text)
            self.assertIn("/api/create", response.text)
            self.assertIn("/api/evaluate", response.text)
            self.assertIn("/api/export/", response.text)
            self.assertIn("qualitySummary", response.text)
            self.assertIn("evaluationSummary", response.text)

    def test_web_main_accepts_custom_port(self):
        with patch("uvicorn.run") as run:
            web_main(["--host", "127.0.0.1", "--port", "8001"])

        run.assert_called_once_with(
            "studio.web.main:app",
            host="127.0.0.1",
            port=8001,
            reload=False,
        )

    def test_web_main_reports_port_in_use_before_uvicorn(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        try:
            with patch("uvicorn.run") as run:
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        web_main(["--host", "127.0.0.1", "--port", str(port)])
        finally:
            sock.close()

        self.assertEqual(raised.exception.code, 1)
        self.assertIn("--port 8001", stderr.getvalue())
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
