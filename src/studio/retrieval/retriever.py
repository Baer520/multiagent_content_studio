from __future__ import annotations

from studio.models.schemas import RetrievedChunk
from studio.vectorstores import LocalMilvusLikeStore


class Retriever:
    def __init__(self, store: LocalMilvusLikeStore, top_k: int = 5):
        self.store = store
        self.top_k = top_k

    def retrieve(self, collection_name: str, query: str) -> list[RetrievedChunk]:
        return self.store.search(collection_name, query, self.top_k)

