import json
import tempfile
import unittest
from pathlib import Path

from studio.config import StudioConfig
from studio.mcp import (
    HttpMCPClient,
    MCPClient,
    ResolveSourceMetadataTool,
    ToolPermissionPolicy,
    ToolRegistry,
)
from studio.models import Citation, RetrievedChunk
from studio.studio import ContentStudio


class RecordingTransport:
    def __init__(self, response: dict[str, object] | Exception | str):
        self.response = response
        self.calls = []

    def __call__(self, url: str, payload: dict[str, object], timeout_seconds: int) -> dict[str, object]:
        self.calls.append((url, payload, timeout_seconds))
        if isinstance(self.response, Exception):
            raise self.response
        if isinstance(self.response, str):
            raise ValueError(self.response)
        return self.response


def _citation_and_chunk():
    chunk = RetrievedChunk(
        chunk_id="c1",
        content="private raw chunk text",
        score=0.9,
        metadata={"source": "note.md", "section": "Intro", "api_key": "secret"},
        source="note.md",
    )
    citation = Citation(
        citation_id="C1",
        chunk_id="c1",
        claim="Claim",
        source="note.md",
        evidence_text="private raw chunk text",
    )
    return citation, chunk


class Phase4HMcpPermissionTests(unittest.TestCase):
    def test_http_mcp_client_uses_transport_without_leaking_raw_inputs(self):
        transport = RecordingTransport({"status": "ok", "metadata": {"owner": "private"}})
        client = HttpMCPClient(
            server_url="http://mcp.example/tools",
            timeout_seconds=7,
            transport=transport,
        )

        response = client.call_tool(
            "resolve_source_metadata",
            {
                "citation_id": "C1",
                "chunk_id": "c1",
                "source": "note.md",
                "metadata_keys": ["section", "source"],
            },
        )

        self.assertEqual(response["status"], "ok")
        url, payload, timeout = transport.calls[0]
        self.assertEqual(url, "http://mcp.example/tools")
        self.assertEqual(timeout, 7)
        self.assertEqual(payload["tool"], "resolve_source_metadata")
        payload_text = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("private raw chunk text", payload_text)
        self.assertNotIn("api_key", payload_text.lower())
        self.assertNotIn("secret", payload_text.lower())

    def test_permission_policy_denies_unlisted_tool_without_calling_client(self):
        policy = ToolPermissionPolicy(["allowed_tool"])
        tool = ResolveSourceMetadataTool(MCPClient(), permission_policy=policy)
        citation, chunk = _citation_and_chunk()

        summary = tool.resolve(citation, chunk)

        self.assertEqual(summary.status, "denied")
        self.assertIn("not allowed", summary.error_summary)
        self.assertNotIn("private raw chunk text", str(summary))

    def test_server_error_records_failed_summary_without_raising(self):
        transport = RecordingTransport(RuntimeError("server unavailable"))
        client = HttpMCPClient(
            server_url="http://mcp.example/tools",
            timeout_seconds=5,
            transport=transport,
        )
        tool = ResolveSourceMetadataTool(client, permission_policy=ToolPermissionPolicy(["resolve_source_metadata"]))
        citation, chunk = _citation_and_chunk()

        summary = tool.resolve(citation, chunk)

        self.assertEqual(summary.status, "failed")
        self.assertIn("server unavailable", summary.error_summary)
        self.assertNotIn("private raw chunk text", str(summary))

    def test_server_metadata_mode_records_tool_permissions_in_status_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            transport = RecordingTransport({"status": "ok"})
            registry = ToolRegistry.from_config(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    graph_mode="agentic",
                    mcp_tools_mode="server_metadata_only",
                    mcp_server_url="http://mcp.example/tools",
                    mcp_allowed_tools=["resolve_source_metadata"],
                    mcp_timeout_seconds=4,
                ),
                transport=transport,
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    runs_dir=root / "runs",
                    graph_mode="agentic",
                    mcp_tools_mode="server_metadata_only",
                    mcp_server_url="http://mcp.example/tools",
                    mcp_allowed_tools=["resolve_source_metadata"],
                    mcp_timeout_seconds=4,
                    trace_mode="metadata_only",
                ),
                tool_registry=registry,
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")
            status = studio.get_status(str(result.task_id))
            exported = studio.export_article(str(result.task_id), "json")

            self.assertGreaterEqual(len(result.tool_calls), 1)
            self.assertEqual(transport.calls[0][0], "http://mcp.example/tools")
            self.assertEqual(status["tools"]["allowed_tools"], ["resolve_source_metadata"])
            self.assertEqual(status["tools"]["denied_count"], 0)
            self.assertEqual(exported["tool_calls"][0]["tool_name"], "resolve_source_metadata")
            self.assertNotIn("LangGraph coordinates", json.dumps(exported["tool_calls"], ensure_ascii=False))
            self.assertNotIn("raw_payload", json.dumps(exported).lower())


if __name__ == "__main__":
    unittest.main()
