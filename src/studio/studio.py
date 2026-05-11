from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from studio.config import StudioConfig
from studio.graph import run_mvp_graph
from studio.ingestion import load_documents, split_documents
from studio.models.schemas import ArticleResult, IngestReport
from studio.retrieval import Retriever
from studio.vectorstores import LocalMilvusLikeStore


class ContentStudio:
    def __init__(self, config: StudioConfig | None = None):
        self.config = config or StudioConfig.default()
        self.store = LocalMilvusLikeStore(self.config.index_dir)

    def ingest_documents(self, path: str | Path, collection_name: str) -> IngestReport:
        documents = load_documents(path)
        chunks = split_documents(documents, self.config.chunk_size, self.config.chunk_overlap)
        self.store.upsert_documents(collection_name, chunks)
        return IngestReport(
            collection_name=collection_name,
            indexed_documents=len(documents),
            chunk_count=len(chunks),
        )

    def create_article(self, topic: str, collection_name: str) -> ArticleResult:
        retriever = Retriever(self.store, self.config.default_top_k)
        return run_mvp_graph(topic, collection_name, retriever)

    @staticmethod
    def to_dict(result: ArticleResult | IngestReport) -> dict[str, object]:
        return asdict(result)
