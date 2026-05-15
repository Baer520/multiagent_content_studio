import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import BaseTool

from studio.config import StudioConfig
from studio.mcp import MCPClient, ResolveSourceMetadataTool, ToolRegistry
from studio.models import Citation, RetrievedChunk
from studio.studio import ContentStudio
from studio.vectorstores import LocalMilvusLikeStore


class FailingMCPClient(MCPClient):
    def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        raise RuntimeError(f"{name} failed")


class RecordingMCPClient(MCPClient):
    def __init__(self):
        self.arguments: dict[str, object] | None = None

    def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        self.arguments = arguments
        return {"tool": name, "status": "ok"}


class Phase4DMcpToolTests(unittest.TestCase):
    def test_resolve_source_metadata_tool_is_langchain_base_tool_and_sanitizes_payload(self):
        tool = ResolveSourceMetadataTool(MCPClient())
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="secret raw chunk text",
            score=0.9,
            metadata={"source": "note.md", "section": "Intro", "api_key": "secret"},
            source="note.md",
        )
        citation = Citation(
            citation_id="C1",
            chunk_id="c1",
            claim="Claim",
            source="note.md",
            evidence_text="secret raw chunk text",
        )

        summary = tool.resolve(citation, chunk)
        payload = json.dumps(summary.__dict__, ensure_ascii=False)

        self.assertIsInstance(tool, BaseTool)
        self.assertEqual(summary.tool_name, "resolve_source_metadata")
        self.assertEqual(summary.status, "succeeded")
        self.assertEqual(summary.citation_id, "C1")
        self.assertEqual(summary.chunk_id, "c1")
        self.assertNotIn("secret raw chunk text", payload)
        self.assertNotIn("api_key", payload.lower())
        self.assertNotIn("secret", payload.lower())
        self.assertEqual(summary.input_summary["metadata_keys"], ["section", "source"])

    def test_tool_client_receives_metadata_keys_without_metadata_values(self):
        client = RecordingMCPClient()
        tool = ResolveSourceMetadataTool(client)
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="raw content",
            score=0.9,
            metadata={"source": "note.md", "section": "Intro", "owner": "confidential-owner"},
            source="note.md",
        )
        citation = Citation("C1", "c1", "Claim", "note.md", "raw content")

        tool.resolve(citation, chunk)

        payload = json.dumps(client.arguments, ensure_ascii=False)
        self.assertIn("metadata_keys", payload)
        self.assertNotIn("confidential-owner", payload)
        self.assertNotIn("raw content", payload)

    def test_tool_failure_records_failed_summary_without_raising(self):
        tool = ResolveSourceMetadataTool(FailingMCPClient())
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="raw content",
            score=0.9,
            metadata={"source": "note.md"},
            source="note.md",
        )
        citation = Citation("C1", "c1", "Claim", "note.md", "raw content")

        summary = tool.resolve(citation, chunk)

        self.assertEqual(summary.status, "failed")
        self.assertIn("failed", summary.error_summary)
        self.assertNotIn("raw content", str(summary))

    def test_tool_registry_returns_default_resolver(self):
        registry = ToolRegistry.default()

        self.assertIsInstance(registry.get("resolve_source_metadata"), ResolveSourceMetadataTool)


class Phase4DMcpWorkflowTests(unittest.TestCase):
    def test_mvp_mode_does_not_generate_tool_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    mcp_tools_mode="metadata_only",
                    trace_mode="metadata_only",
                )
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")

            self.assertEqual(result.tool_calls, [])
            self.assertNotIn("tool:resolve_source_metadata", [event.step for event in result.trace_events])

    def test_agentic_metadata_tools_are_persisted_exported_and_traced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    graph_mode="agentic",
                    mcp_tools_mode="metadata_only",
                    trace_mode="metadata_only",
                )
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")
            status = studio.get_status(str(result.task_id))
            exported = studio.export_article(str(result.task_id), "json")

            self.assertGreaterEqual(len(result.tool_calls), 1)
            self.assertEqual(result.tool_calls[0].tool_name, "resolve_source_metadata")
            self.assertEqual(status["tools"]["tool_call_count"], len(result.tool_calls))
            self.assertEqual(status["tools"]["failed_count"], 0)
            self.assertIn("resolve_source_metadata", status["tools"]["tool_names"])
            self.assertEqual(exported["tool_calls"][0]["tool_name"], "resolve_source_metadata")
            self.assertIn("tool:resolve_source_metadata", [event.step for event in result.trace_events])
            self.assertIn("tool:resolve_source_metadata", " ".join(result.agentic_loop_summary.route_decisions))
            self.assertEqual(exported["retrieved_chunks"][0]["content"], "")
            tool_text = json.dumps(exported["tool_calls"], ensure_ascii=False)
            self.assertNotIn("LangGraph coordinates", tool_text)
            self.assertNotIn("api_key", tool_text.lower())

    def test_agentic_tool_failure_does_not_break_create(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMilvusLikeStore(Path(tmp))
            store.upsert_documents(
                "notes",
                [
                    Document(
                        page_content="LangGraph coordinates stateful agent workflows.",
                        metadata={"chunk_id": "c1", "source": "note.md"},
                    )
                ],
            )
            root = Path(tmp) / "root"
            registry = ToolRegistry({"resolve_source_metadata": ResolveSourceMetadataTool(FailingMCPClient())})
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    graph_mode="agentic",
                    mcp_tools_mode="metadata_only",
                    trace_mode="metadata_only",
                ),
                tool_registry=registry,
            )
            studio.store = store

            result = studio.create_article("LangGraph workflows", "notes")

            self.assertTrue(result.citation_passed)
            self.assertEqual(result.tool_calls[0].status, "failed")
            self.assertIsNotNone(result.quality_report)


if __name__ == "__main__":
    unittest.main()
