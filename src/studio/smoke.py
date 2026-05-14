from __future__ import annotations

from dataclasses import asdict, dataclass

from langchain_core.documents import Document

from studio.embeddings import BgeEmbeddingModel
from studio.vectorstores import MilvusVectorStore


@dataclass(frozen=True)
class MilvusSmokeReport:
    passed: bool
    collection_name: str
    milvus_uri: str
    chunk_count: int
    top_hit_chunk_id: str | None
    embedding_model: str
    embedding_dimension: int
    cleanup: bool
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def run_milvus_smoke(
    uri: str,
    collection_name: str,
    model_name: str,
    dimension: int,
    cleanup: bool = True,
    embedding_model: object | None = None,
    client: object | None = None,
) -> MilvusSmokeReport:
    from pymilvus import MilvusClient

    resolved_client = client or MilvusClient(uri=uri)
    if resolved_client.has_collection(collection_name):
        resolved_client.drop_collection(collection_name)

    resolved_embedding = embedding_model or BgeEmbeddingModel.create(
        model_name=model_name,
        dimension=dimension,
    )
    store = MilvusVectorStore(uri=uri, embedding_model=resolved_embedding, client=resolved_client)
    store.upsert_documents(
        collection_name,
        [
            Document(
                page_content=(
                    "Milvus stores vector embeddings and metadata for retrieval augmented generation."
                ),
                metadata={
                    "chunk_id": "smoke_milvus",
                    "source": "smoke.md",
                    "section": "Milvus",
                },
            ),
            Document(
                page_content=(
                    "LangGraph coordinates stateful agent workflow nodes and conditional routing."
                ),
                metadata={
                    "chunk_id": "smoke_langgraph",
                    "source": "smoke.md",
                    "section": "LangGraph",
                },
            ),
        ],
    )
    hits = store.search(collection_name, "What stores vector embeddings for RAG?", top_k=2)
    top_hit_chunk_id = hits[0].chunk_id if hits else None
    chunk_count = store.count(collection_name)
    passed = chunk_count == 2 and top_hit_chunk_id == "smoke_milvus"
    if cleanup and resolved_client.has_collection(collection_name):
        resolved_client.drop_collection(collection_name)

    return MilvusSmokeReport(
        passed=passed,
        collection_name=collection_name,
        milvus_uri=uri,
        chunk_count=chunk_count,
        top_hit_chunk_id=top_hit_chunk_id,
        embedding_model=str(getattr(resolved_embedding, "model_name", model_name)),
        embedding_dimension=int(getattr(resolved_embedding, "dimension", dimension)),
        cleanup=cleanup,
        failure_reason=None if passed else "Milvus smoke query did not return the expected top hit.",
    )
