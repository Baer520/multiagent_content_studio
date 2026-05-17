import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from studio.main import main
from studio.vectorstores import LocalMilvusLikeStore


class CollectionMetadataTests(unittest.TestCase):
    def test_store_lists_collection_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp)
            store = LocalMilvusLikeStore(index_dir)
            store.upsert_documents(
                "notes",
                [
                    Document(
                        page_content="Milvus stores embeddings with metadata.",
                        metadata={"chunk_id": "c1", "source": "note.md", "section": "Intro"},
                    ),
                    Document(
                        page_content="BAAI BGE embeddings power semantic retrieval.",
                        metadata={"chunk_id": "c2", "source": "note.md", "section": "Search"},
                    ),
                ],
            )

            collections = store.list_collections()

            self.assertEqual(len(collections), 1)
            self.assertEqual(collections[0].name, "notes")
            self.assertEqual(collections[0].chunk_count, 2)
            self.assertEqual(collections[0].backend, "local_json")
            self.assertEqual(collections[0].index_path, (index_dir / "notes.json").as_posix())
            self.assertIsNone(collections[0].milvus_uri)
            self.assertEqual(collections[0].vector_field, "embedding")
            self.assertEqual(collections[0].primary_key, "chunk_id")
            self.assertEqual(collections[0].metric_type, "COSINE")
            self.assertIsNone(collections[0].index_type)
            self.assertEqual(collections[0].index_params, {})
            self.assertEqual(collections[0].metadata_fields, ["section", "source"])

    def test_store_drops_existing_collection_with_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp)
            store = LocalMilvusLikeStore(index_dir)
            store.upsert_documents(
                "notes",
                [
                    Document(
                        page_content="Milvus stores embeddings with metadata.",
                        metadata={"chunk_id": "c1", "source": "note.md", "section": "Intro"},
                    ),
                ],
            )

            report = store.drop_collection("notes")

            self.assertTrue(report.succeeded)
            self.assertEqual(report.operation, "drop")
            self.assertEqual(report.collection_name, "notes")
            self.assertEqual(report.backend, "local_json")
            self.assertEqual(report.chunk_count_before, 1)
            self.assertFalse((index_dir / "notes.json").exists())
            self.assertEqual(store.list_collections(), [])

    def test_store_reports_missing_collection_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMilvusLikeStore(Path(tmp))

            report = store.drop_collection("missing")

            self.assertFalse(report.succeeded)
            self.assertEqual(report.error_summary, "Collection does not exist: missing")

    def test_collections_cli_outputs_collection_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# Retrieval\n\nMilvus stores embeddings and chunk metadata.",
                encoding="utf-8",
            )
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    with patch("sys.argv", ["studio", "ingest", "--path", "docs", "--collection", "notes"]):
                        main()

                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    with patch("sys.argv", ["studio", "collections"]):
                        main()
            finally:
                os.chdir(previous_cwd)

            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload[0]["name"], "notes")
            self.assertEqual(payload[0]["chunk_count"], 1)
            self.assertEqual(payload[0]["backend"], "local_json")
            self.assertTrue(payload[0]["index_path"].endswith("data/indexes/notes.json"))
            self.assertIsNone(payload[0]["milvus_uri"])

    def test_drop_collection_cli_requires_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with patch("sys.argv", ["studio", "drop-collection", "--collection", "notes"]):
                        with self.assertRaises(SystemExit):
                            main()
            finally:
                os.chdir(previous_cwd)

            self.assertIn("--yes", stderr.getvalue())

    def test_drop_collection_cli_outputs_operation_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# Retrieval\n\nMilvus stores embeddings and chunk metadata.",
                encoding="utf-8",
            )
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    with patch("sys.argv", ["studio", "ingest", "--path", "docs", "--collection", "notes"]):
                        main()

                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    with patch(
                        "sys.argv",
                        ["studio", "drop-collection", "--collection", "notes", "--yes"],
                    ):
                        main()
            finally:
                os.chdir(previous_cwd)

            payload = json.loads(stdout.getvalue())
            self.assertTrue(payload["succeeded"])
            self.assertEqual(payload["operation"], "drop")
            self.assertEqual(payload["collection_name"], "notes")
            self.assertEqual(payload["backend"], "local_json")
            self.assertEqual(payload["chunk_count_before"], 1)
            self.assertFalse((root / "data" / "indexes" / "notes.json").exists())

    def test_reset_collection_cli_outputs_reset_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# Retrieval\n\nMilvus stores embeddings and chunk metadata.",
                encoding="utf-8",
            )
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    with patch("sys.argv", ["studio", "ingest", "--path", "docs", "--collection", "notes"]):
                        main()

                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    with patch(
                        "sys.argv",
                        ["studio", "reset-collection", "--collection", "notes", "--yes"],
                    ):
                        main()
            finally:
                os.chdir(previous_cwd)

            payload = json.loads(stdout.getvalue())
            self.assertTrue(payload["succeeded"])
            self.assertEqual(payload["operation"], "reset")
            self.assertEqual(payload["collection_name"], "notes")
            self.assertEqual(payload["chunk_count_before"], 1)
            self.assertFalse((root / "data" / "indexes" / "notes.json").exists())

    def test_ingest_cli_outputs_pdf_parse_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            broken_pdf = docs / "broken.pdf"
            broken_pdf.write_bytes(b"not a pdf")
            (docs / "note.md").write_text("# Note\n\nMarkdown still indexes.", encoding="utf-8")
            previous_cwd = Path.cwd()
            os.chdir(root)
            try:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    with patch("sys.argv", ["studio", "ingest", "--path", "docs", "--collection", "notes"]):
                        main()
            finally:
                os.chdir(previous_cwd)

            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["indexed_documents"], 1)
            self.assertEqual(payload["failed_documents"], ["docs/broken.pdf"])
            self.assertEqual(len(payload["pdf_reports"]), 1)
            self.assertEqual(payload["pdf_reports"][0]["source"], "docs/broken.pdf")
            self.assertEqual(payload["pdf_reports"][0]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
