from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from studio.models.schemas import Citation, RetrievedChunk


class LocalDraftProvider(Runnable[dict[str, Any], tuple[str, list[Citation]]]):
    provider_name = "local"
    model_name = "deterministic-fallback"

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> tuple[str, list[Citation]]:
        topic = str(input["topic"])
        chunks = input.get("chunks", [])
        return self.generate_article(topic, list(chunks))

    def generate_article(self, topic: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        # Phase 1 使用 deterministic fallback 保证测试稳定；后续真实模型必须替换为
        # LangChain ChatModel / Runnable，而不是在业务代码里直接调用模型 SDK。
        lines = [f"# {topic}", "", "## Key Findings"]
        citations: list[Citation] = []
        for index, chunk in enumerate(chunks, start=1):
            citation_id = f"C{index}"
            claim = _first_sentence(chunk.content)
            evidence_text = _evidence_excerpt(chunk.content)
            lines.append(f"- {claim} [{citation_id}]")
            citations.append(
                Citation(
                    citation_id=citation_id,
                    chunk_id=chunk.chunk_id,
                    claim=claim,
                    source=chunk.source,
                    evidence_text=evidence_text,
                )
            )
        if not chunks:
            lines.append("- Insufficient retrieved context to produce grounded claims.")
        return "\n".join(lines), citations


def _first_sentence(text: str) -> str:
    normalized = " ".join(text.split())
    for marker in ("。", ". "):
        if marker in normalized:
            return normalized.split(marker, 1)[0].strip() + marker.strip()
    return normalized[:180]


def _evidence_excerpt(text: str) -> str:
    paragraphs = [paragraph.strip() for paragraph in text.strip().split("\n\n") if paragraph.strip()]
    if len(paragraphs) > 1:
        return paragraphs[1]
    if paragraphs:
        return paragraphs[0][:180]
    return ""
