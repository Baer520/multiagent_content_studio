from __future__ import annotations

from studio.llms.providers import LocalDraftProvider
from studio.models.schemas import Citation, RetrievedChunk


class ModelRouter:
    """Domestic-model-first router boundary with a deterministic local fallback."""

    def __init__(self) -> None:
        self.local_provider = LocalDraftProvider()

    def generate_article(self, topic: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        return self.local_provider.generate_article(topic, chunks)

