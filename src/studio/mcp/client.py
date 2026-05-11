from __future__ import annotations


class MCPClient:
    """Placeholder boundary for future MCP tools."""

    def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"tool": name, "arguments": arguments, "status": "not_configured"}

