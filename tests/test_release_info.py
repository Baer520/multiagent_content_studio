import contextlib
import io
import json
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import __version__
from studio.main import main
from studio.release import build_release_info


class ReleaseInfoTests(unittest.TestCase):
    def test_package_version_matches_pyproject(self):
        pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

        self.assertEqual(__version__, pyproject["project"]["version"])

    def test_release_info_contains_acceptance_entrypoints(self):
        info = build_release_info()

        self.assertEqual(info.version, __version__)
        self.assertEqual(info.status, "internal_alpha")
        self.assertIn("studio.main demo", info.demo_command)
        self.assertTrue(any("ruff" in command and "check src tests" in command for command in info.verification_commands))
        self.assertIn("docs/real_service_acceptance.md", info.docs)

    def test_release_info_docs_exist(self):
        info = build_release_info()

        for doc in info.docs:
            self.assertTrue(Path(doc).exists(), doc)

    def test_release_info_cli_outputs_json(self):
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            with patch("sys.argv", ["studio", "release-info"]):
                main()

        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["version"], __version__)
        self.assertEqual(payload["status"], "internal_alpha")
        self.assertIn("demo", payload["demo_command"])


if __name__ == "__main__":
    unittest.main()
