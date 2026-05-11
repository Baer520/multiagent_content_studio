from __future__ import annotations

from dataclasses import dataclass, field

from studio.models.schemas import Citation, RetrievedChunk


@dataclass
class RagContentState:
    topic: str
    collection_name: str
    search_queries: list[str] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    draft: str | None = None
    citations_used: list[Citation] = field(default_factory=list)
    citation_passed: bool = False
    model_policy: dict[str, str] = field(default_factory=dict)
    execution_trace: list[str] = field(default_factory=list)
    mcp_tool_calls: list[str] = field(default_factory=list)
    model_usage: list[str] = field(default_factory=list)

