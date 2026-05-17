from __future__ import annotations

import time
from typing import Any, ClassVar

from langchain_core.tools import BaseTool
from pydantic import PrivateAttr

from studio.mcp.client import HttpMCPClient, MCPClient, Transport
from studio.models import Citation, RetrievedChunk, ToolCallSummary


SENSITIVE_METADATA_KEYS = {"api_key", "apikey", "authorization", "password", "secret", "token"}


class ToolPermissionPolicy:
    def __init__(self, allowed_tools: list[str] | None = None):
        self.allowed_tools = list(allowed_tools or ["resolve_source_metadata"])

    def allows(self, name: str) -> bool:
        return name in self.allowed_tools


class ResolveSourceMetadataTool(BaseTool):
    name: ClassVar[str] = "resolve_source_metadata"
    description: ClassVar[str] = "Resolve citation source metadata without exposing retrieved chunk content."

    _client: MCPClient = PrivateAttr()
    _permission_policy: ToolPermissionPolicy = PrivateAttr()

    def __init__(
        self,
        client: MCPClient | None = None,
        permission_policy: ToolPermissionPolicy | None = None,
    ):
        super().__init__()
        self._client = client or MCPClient()
        self._permission_policy = permission_policy or ToolPermissionPolicy([self.name])

    def resolve(self, citation: Citation, chunk: RetrievedChunk | None) -> ToolCallSummary:
        start = time.perf_counter()
        arguments = _tool_arguments(citation, chunk)
        if not self._permission_policy.allows(self.name):
            return ToolCallSummary(
                tool_name=self.name,
                status="denied",
                latency_ms=_elapsed_ms(start),
                citation_id=citation.citation_id,
                chunk_id=citation.chunk_id,
                source=citation.source,
                input_summary=_input_summary(arguments),
                output_summary={},
                error_summary=f"Tool is not allowed: {self.name}",
            )
        try:
            response = self._client.call_tool(self.name, arguments)
            return ToolCallSummary(
                tool_name=self.name,
                status="succeeded",
                latency_ms=_elapsed_ms(start),
                citation_id=citation.citation_id,
                chunk_id=citation.chunk_id,
                source=citation.source,
                input_summary=_input_summary(arguments),
                output_summary=_output_summary(response, arguments),
            )
        except Exception as exc:
            return ToolCallSummary(
                tool_name=self.name,
                status="failed",
                latency_ms=_elapsed_ms(start),
                citation_id=citation.citation_id,
                chunk_id=citation.chunk_id,
                source=citation.source,
                input_summary=_input_summary(arguments),
                output_summary={},
                error_summary=str(exc),
            )

    def _run(self, **kwargs: Any) -> dict[str, object]:
        if not self._permission_policy.allows(self.name):
            return {"status": "denied", "error_summary": f"Tool is not allowed: {self.name}"}
        response = self._client.call_tool(self.name, kwargs)
        return _output_summary(response, kwargs)


class ToolRegistry:
    def __init__(self, tools: dict[str, ResolveSourceMetadataTool] | None = None):
        self._tools = tools or {"resolve_source_metadata": ResolveSourceMetadataTool()}

    @classmethod
    def default(cls) -> "ToolRegistry":
        return cls()

    @classmethod
    def from_config(cls, config: Any, transport: Transport | None = None) -> "ToolRegistry":
        policy = ToolPermissionPolicy(list(config.mcp_allowed_tools or ["resolve_source_metadata"]))
        if str(config.mcp_tools_mode).lower() == "server_metadata_only":
            if not config.mcp_server_url:
                client: MCPClient = MCPClient()
            else:
                client = HttpMCPClient(
                    server_url=str(config.mcp_server_url),
                    timeout_seconds=int(config.mcp_timeout_seconds),
                    transport=transport,
                )
        else:
            client = MCPClient()
        return cls({"resolve_source_metadata": ResolveSourceMetadataTool(client, policy)})

    def get(self, name: str) -> ResolveSourceMetadataTool:
        return self._tools[name]

    @property
    def allowed_tools(self) -> list[str]:
        tool = self._tools.get("resolve_source_metadata")
        if tool is None:
            return []
        return list(tool._permission_policy.allowed_tools)


def _tool_arguments(citation: Citation, chunk: RetrievedChunk | None) -> dict[str, object]:
    metadata_keys = sorted(_sanitized_metadata(chunk.metadata if chunk is not None else {}).keys())
    return {
        "citation_id": citation.citation_id,
        "chunk_id": citation.chunk_id,
        "source": citation.source,
        "metadata_keys": metadata_keys,
    }


def _sanitized_metadata(metadata: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in metadata.items()
        if key.lower() not in SENSITIVE_METADATA_KEYS
    }


def _input_summary(arguments: dict[str, object]) -> dict[str, object]:
    return {
        "citation_id": arguments.get("citation_id"),
        "chunk_id": arguments.get("chunk_id"),
        "source": arguments.get("source"),
        "metadata_keys": list(arguments.get("metadata_keys", [])),
    }


def _output_summary(response: dict[str, object], arguments: dict[str, object]) -> dict[str, object]:
    return {
        "resolved": response.get("status") != "not_configured",
        "metadata_keys": list(arguments.get("metadata_keys", [])),
        "source_summary": str(arguments.get("source", "")),
    }


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
