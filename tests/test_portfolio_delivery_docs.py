import unittest
from pathlib import Path


class PortfolioDeliveryDocsTests(unittest.TestCase):
    def test_deployment_scripts_and_video_script_exist(self):
        expected = [
            Path("scripts/run_web_demo.ps1"),
            Path("scripts/run_checks.ps1"),
            Path("docs/deployment.md"),
            Path("docs/demo_video_script.md"),
        ]

        for path in expected:
            self.assertTrue(path.exists(), str(path))

    def test_demo_video_script_mentions_core_flow(self):
        text = Path("docs/demo_video_script.md").read_text(encoding="utf-8")

        for keyword in ("doctor", "upload", "Ingest", "Create", "Evaluate", "Export"):
            self.assertIn(keyword, text)

    def test_deployment_doc_documents_web_command_and_port_override(self):
        text = Path("docs/deployment.md").read_text(encoding="utf-8")

        self.assertIn("python -m studio.web.main", text)
        self.assertIn("--port 8001", text)
        self.assertIn("uv sync --extra web", text)


if __name__ == "__main__":
    unittest.main()
