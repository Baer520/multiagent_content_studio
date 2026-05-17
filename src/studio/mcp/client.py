from __future__ import annotations

import json
from typing import Callable
from urllib import request


class MCPClient:
    """Placeholder boundary for future MCP tools."""

    def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"tool": name, "arguments": arguments, "status": "not_configured"}


Transport = Callable[[str, dict[str, object], int], dict[str, object]]


class HttpMCPClient(MCPClient):
    def __init__(
        self,
        server_url: str,
        timeout_seconds: int = 5,
        transport: Transport | None = None,
    ):
        self.server_url = server_url
        self.timeout_seconds = timeout_seconds
        self._transport = transport or _post_json

    def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        payload = {"tool": name, "arguments": arguments}
        return self._transport(self.server_url, payload, self.timeout_seconds)


def _post_json(url: str, payload: dict[str, object], timeout_seconds: int) -> dict[str, object]:
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout_seconds) as response:
        body = response.read().decode("utf-8")
    decoded = json.loads(body)
    if not isinstance(decoded, dict):
        raise ValueError("MCP server response must be a JSON object")
    return decoded
