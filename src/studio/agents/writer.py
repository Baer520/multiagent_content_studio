from __future__ import annotations

from studio.llms import ModelRouter
from studio.models.schemas import Citation, RetrievedChunk


class GroundedWriter:
    def __init__(self, model_router: ModelRouter):
        self.model_router = model_router

    def write(self, topic: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        return self.model_router.generate_article(topic, chunks)

