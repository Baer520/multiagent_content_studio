import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from studio.web.main import create_app


class WebUploadQueueTests(unittest.TestCase):
    def setUp(self):
        self._env_patch = patch.dict(os.environ, {}, clear=True)
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()

    def test_upload_markdown_files_returns_saved_docs_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(root_dir=Path(tmp)))

            response = client.post(
                "/api/upload",
                files=[
                    ("files", ("notes.md", b"# Notes\n\nRAG upload test.", "text/markdown")),
                    ("files", ("ignore.csv", b"a,b\n1,2", "text/csv")),
                ],
            )

            payload = response.json()
            saved_path = Path(payload["path"])
            self.assertEqual(response.status_code, 200)
            self.assertEqual(payload["accepted_files"], ["notes.md"])
            self.assertEqual(payload["rejected_files"], ["ignore.csv"])
            self.assertTrue(saved_path.exists())
            self.assertTrue((saved_path / "notes.md").exists())

    def test_upload_path_can_be_ingested_by_queued_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(root_dir=Path(tmp)))
            upload = client.post(
                "/api/upload",
                files=[("files", ("notes.md", b"# Notes\n\nQueue ingest test.", "text/markdown"))],
            ).json()

            created = client.post(
                "/api/jobs/ingest",
                json={"path": upload["path"], "collection": "uploaded_notes"},
            )
            job_id = created.json()["job_id"]
            status = client.get(f"/api/jobs/{job_id}")

            self.assertEqual(created.status_code, 200)
            self.assertEqual(status.status_code, 200)
            self.assertEqual(status.json()["status"], "succeeded")
            self.assertEqual(status.json()["result"]["collection_name"], "uploaded_notes")
            self.assertGreater(status.json()["result"]["chunk_count"], 0)

    def test_missing_job_returns_404(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(root_dir=Path(tmp)))

            response = client.get("/api/jobs/job_missing")

            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()["detail"], "Job not found")

    def test_dashboard_exposes_upload_and_queue_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(root_dir=Path(tmp)))

            response = client.get("/")

            self.assertEqual(response.status_code, 200)
            self.assertIn("/api/upload", response.text)
            self.assertIn("/api/jobs/ingest", response.text)
            self.assertIn("jobMetric", response.text)


if __name__ == "__main__":
    unittest.main()
