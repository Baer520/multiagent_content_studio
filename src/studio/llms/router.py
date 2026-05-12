from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from studio.llms.providers import LocalDraftProvider
from studio.models.schemas import Citation, RetrievedChunk


class ModelRouter(Runnable[dict[str, Any], tuple[str, list[Citation]]]):
    """Domestic-model-first router boundary with a deterministic local fallback."""

    def __init__(self) -> None:
        self.local_provider = LocalDraftProvider()

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> tuple[str, list[Citation]]:
        # Router 只负责选择 Runnable provider；这样 Phase 2/3 接入真实模型时，
        # 调用链仍保持 LangChain Runnable 边界。
        return self.local_provider.invoke(input, config=config, **kwargs)

    def generate_article(self, topic: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        return self.invoke({"topic": topic, "chunks": chunks})
