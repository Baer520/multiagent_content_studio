from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from studio.models.schemas import RerankSummary, RetrievedChunk
from studio.retrieval.reranker import Reranker
from studio.vectorstores import LocalMilvusLikeStore


class Retriever(Runnable[dict[str, Any], list[RetrievedChunk]]):
    def __init__(
        self,
        store: LocalMilvusLikeStore,
        top_k: int = 5,
        reranker: Reranker | None = None,
        candidate_multiplier: int = 1,
        reranker_top_n: int | None = None,
    ):
        self.store = store
        self.top_k = top_k
        self.reranker = reranker
        self.candidate_multiplier = max(candidate_multiplier, 1)
        self.reranker_top_n = reranker_top_n or top_k
        self.last_rerank_summary: RerankSummary | None = None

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
        candidate_count = self.top_k * self.candidate_multiplier if self.reranker else self.top_k
        chunks = self.store.search(collection_name, query, candidate_count)
        if self.reranker is None:
            self.last_rerank_summary = None
            return chunks
        result = self.reranker.rerank(query, chunks, self.reranker_top_n)
        self.last_rerank_summary = result.summary
        return result.chunks
