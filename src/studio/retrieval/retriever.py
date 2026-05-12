from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from studio.models.schemas import RetrievedChunk
from studio.vectorstores import LocalMilvusLikeStore


class Retriever(Runnable[dict[str, Any], list[RetrievedChunk]]):
    def __init__(self, store: LocalMilvusLikeStore, top_k: int = 5):
        self.store = store
        self.top_k = top_k

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[RetrievedChunk]:
        collection_name = str(input["collection_name"])
        query = str(input["query"])
        return self.retrieve(collection_name, query)

    def retrieve(self, collection_name: str, query: str) -> list[RetrievedChunk]:
        # Phase 1 暂时返回项目内 RetrievedChunk，后续接入 LangChain VectorStoreRetriever
        # 时保持这个 adapter 边界，避免 citation 链路跟随底层向量库重写。
        return self.store.search(collection_name, query, self.top_k)
