from __future__ import annotations

from studio.llms import ModelRouter
from studio.models.schemas import Citation, RetrievedChunk


class GroundedWriter:
    def __init__(self, model_router: ModelRouter):
        self.model_router = model_router

    def write(self, topic: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        # 所有生成调用都经由 LangChain Runnable invoke，避免业务层直接绑定具体模型实现。
        return self.model_router.invoke({"topic": topic, "chunks": chunks})
