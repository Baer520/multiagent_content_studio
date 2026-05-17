import json
import tempfile
import unittest
from pathlib import Path

from studio.config import StudioConfig
from studio.models import TraceEvent
from studio.studio import ContentStudio
from studio.tracing import LangSmithTraceSink


class FakeLangSmithClient:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.runs = []

    def create_run(self, **kwargs):
        if self.fail:
            raise RuntimeError("langsmith unavailable")
        self.runs.append(kwargs)


class Phase4ELangSmithTraceSinkTests(unittest.TestCase):
    def test_tracing_disabled_skips_without_client_call(self):
        client = FakeLangSmithClient()
        sink = LangSmithTraceSink(
            tracing_enabled=False,
            api_key="secret",
            project_name="project",
            client=client,
        )

        summary = sink.deliver("task_1", [TraceEvent(task_id="task_1", step="write")])

        self.assertEqual(summary.status, "skipped")
        self.assertEqual(summary.submitted_count, 0)
        self.assertEqual(client.runs, [])

    def test_missing_api_key_skips_with_clear_reason(self):
        sink = LangSmithTraceSink(
            tracing_enabled=True,
            api_key=None,
            project_name="project",
            client=FakeLangSmithClient(),
        )

        summary = sink.deliver("task_1", [TraceEvent(task_id="task_1", step="write")])

        self.assertEqual(summary.status, "skipped")
        self.assertIn("LANGSMITH_API_KEY", summary.error_summary)

    def test_metadata_only_payload_excludes_sensitive_content(self):
        client = FakeLangSmithClient()
        sink = LangSmithTraceSink(
            tracing_enabled=True,
            api_key="secret-key",
            project_name="project",
            client=client,
        )
        event = TraceEvent(
            task_id="task_1",
            step="write",
            provider="local",
            model="deterministic",
            latency_ms=12,
            retry_count=1,
            chunk_refs=[{"chunk_id": "c1", "source": "note.md"}],
            error_summary=None,
        )

        summary = sink.deliver("task_1", [event])
        payload = json.dumps(client.runs, ensure_ascii=False)

        self.assertEqual(summary.status, "submitted")
        self.assertEqual(summary.submitted_count, 1)
        self.assertIn("metadata", client.runs[0]["extra"])
        self.assertNotIn("secret-key", payload)
        self.assertNotIn("raw chunk", payload)
        self.assertNotIn("prompt", payload.lower())
        self.assertNotIn("evidence_text", payload)

    def test_langsmith_failure_records_failed_summary_without_raising(self):
        sink = LangSmithTraceSink(
            tracing_enabled=True,
            api_key="secret",
            project_name="project",
            client=FakeLangSmithClient(fail=True),
        )

        summary = sink.deliver("task_1", [TraceEvent(task_id="task_1", step="write")])

        self.assertEqual(summary.status, "failed")
        self.assertEqual(summary.submitted_count, 0)
        self.assertIn("unavailable", summary.error_summary)


class Phase4ELangSmithWorkflowTests(unittest.TestCase):
    def test_create_persists_trace_delivery_summary_and_status_export_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            client = FakeLangSmithClient()
            sink = LangSmithTraceSink(
                tracing_enabled=True,
                api_key="secret",
                project_name="project",
                client=client,
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    runs_dir=root / "runs",
                    trace_mode="metadata_only",
                    langsmith_tracing=True,
                    langsmith_api_key="secret",
                    langsmith_project="project",
                ),
                trace_sink=sink,
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")
            status = studio.get_status(str(result.task_id))
            exported = studio.export_article(str(result.task_id), "json")

            self.assertEqual(result.trace_delivery_summary.status, "submitted")
            self.assertEqual(status["trace_delivery"]["status"], "submitted")
            self.assertEqual(exported["trace_delivery_summary"]["status"], "submitted")
            self.assertEqual(len(client.runs), len(result.trace_events))
            exported_text = json.dumps(exported, ensure_ascii=False)
            self.assertNotIn("secret", exported_text.lower())
            self.assertEqual(exported["retrieved_chunks"][0]["content"], "")

    def test_trace_mode_off_keeps_no_events_and_skips_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            client = FakeLangSmithClient()
            sink = LangSmithTraceSink(
                tracing_enabled=True,
                api_key="secret",
                project_name="project",
                client=client,
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    runs_dir=root / "runs",
                    trace_mode="off",
                    langsmith_tracing=True,
                    langsmith_api_key="secret",
                ),
                trace_sink=sink,
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")

            self.assertEqual(result.trace_events, [])
            self.assertEqual(result.trace_delivery_summary.status, "skipped")
            self.assertEqual(client.runs, [])


if __name__ == "__main__":
    unittest.main()
