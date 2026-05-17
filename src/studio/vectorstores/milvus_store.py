from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document

from studio.models.schemas import CollectionInfo, CollectionOperationReport, RetrievedChunk
from studio.vectorstores.schema import (
    DEFAULT_METRIC_TYPE,
    DEFAULT_MILVUS_INDEX_TYPE,
    DEFAULT_PRIMARY_KEY,
    DEFAULT_VECTOR_FIELD,
)


class EmbeddingModel(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class LocalMilvusLikeStore:
    """Local JSON fallback with the same boundary a Milvus adapter will use."""

    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def upsert_documents(self, collection_name: str, documents: list[Document]) -> None:
        # Phase 1 不接真实向量库，仍以 LangChain Document 作为输入边界；
        # Phase 2 替换为 langchain_community / langchain_milvus VectorStore adapter。
        records = [
            {
                "chunk_id": doc.metadata["chunk_id"],
                "content": doc.page_content,
                "metadata": doc.metadata,
                "tokens": sorted(_tokenize(doc.page_content)),
            }
            for doc in documents
        ]
        self._collection_path(collection_name).write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        # 这里是本地词面检索 fallback，只用于无外部服务的 MVP 验证；
        # 真实向量检索必须迁移到 LangChain 官方 VectorStore / Retriever 集成。
        path = self._collection_path(collection_name)
        if not path.exists():
            raise FileNotFoundError(f"Collection does not exist: {collection_name}")
        records = json.loads(path.read_text(encoding="utf-8"))
        query_tokens = _tokenize(query)
        ranked = []
        for record in records:
            score = _cosine_like(query_tokens, set(record["tokens"]))
            ranked.append((score, record))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=record["chunk_id"],
                content=record["content"],
                score=score,
                metadata=record["metadata"],
                source=record["metadata"].get("source", ""),
            )
            for score, record in ranked[:top_k]
            if score > 0
        ]

    def count(self, collection_name: str) -> int:
        path = self._collection_path(collection_name)
        if not path.exists():
            return 0
        return len(json.loads(path.read_text(encoding="utf-8")))

    def list_collections(self) -> list[CollectionInfo]:
        collections = []
        for path in sorted(self.index_dir.glob("*.json")):
            records = json.loads(path.read_text(encoding="utf-8"))
            metadata_fields = sorted(
                {
                    key
                    for record in records
                    for key in record.get("metadata", {})
                    if key != DEFAULT_PRIMARY_KEY
                }
            )
            collections.append(
                CollectionInfo(
                    name=path.stem,
                    chunk_count=len(records),
                    backend="local_json",
                    index_path=path.as_posix(),
                    milvus_uri=None,
                    vector_field=DEFAULT_VECTOR_FIELD,
                    primary_key=DEFAULT_PRIMARY_KEY,
                    metric_type=DEFAULT_METRIC_TYPE,
                    metadata_fields=metadata_fields,
                    index_type=None,
                    index_params={},
                )
            )
        return collections

    def drop_collection(self, collection_name: str) -> CollectionOperationReport:
        path = self._collection_path(collection_name)
        if not path.exists():
            return CollectionOperationReport(
                operation="drop",
                collection_name=collection_name,
                backend="local_json",
                succeeded=False,
                error_summary=f"Collection does not exist: {collection_name}",
            )
        chunk_count_before = self.count(collection_name)
        try:
            path.unlink()
        except Exception as exc:
            return CollectionOperationReport(
                operation="drop",
                collection_name=collection_name,
                backend="local_json",
                succeeded=False,
                chunk_count_before=chunk_count_before,
                error_summary=f"{type(exc).__name__}: {exc}",
            )
        return CollectionOperationReport(
            operation="drop",
            collection_name=collection_name,
            backend="local_json",
            succeeded=True,
            chunk_count_before=chunk_count_before,
        )

    def _collection_path(self, collection_name: str) -> Path:
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", collection_name)
        return self.index_dir / f"{safe_name}.json"


def _tokenize(text: str) -> set[str]:
    english = re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    return set(english + chinese)


def _cosine_like(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    return overlap / math.sqrt(len(left) * len(right))


class MilvusVectorStore:
    """Milvus-backed store using the same adapter boundary as the local fallback."""

    def __init__(
        self,
        uri: str,
        embedding_model: EmbeddingModel,
        client: object | None = None,
    ):
        self.uri = uri
        self.embedding_model = embedding_model
        if client is None:
            from pymilvus import MilvusClient

            client = MilvusClient(uri=uri)
        self.client = client
        self._metadata_fields_by_collection: dict[str, list[str]] = {}

    def upsert_documents(self, collection_name: str, documents: list[Document]) -> None:
        if not self.client.has_collection(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                dimension=self.embedding_model.dimension,
                primary_field_name=DEFAULT_PRIMARY_KEY,
                id_type="string",
                vector_field_name=DEFAULT_VECTOR_FIELD,
                metric_type=DEFAULT_METRIC_TYPE,
                auto_id=False,
                max_length=512,
            )

        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_model.embed_documents(texts)
        records = [
            {
                DEFAULT_PRIMARY_KEY: doc.metadata[DEFAULT_PRIMARY_KEY],
                DEFAULT_VECTOR_FIELD: embedding,
                "content": doc.page_content,
                "metadata": dict(doc.metadata),
                "source": doc.metadata.get("source", ""),
            }
            for doc, embedding in zip(documents, embeddings)
        ]
        if records:
            self.client.insert(collection_name=collection_name, data=records)
            self.client.flush(collection_name)
            self._metadata_fields_by_collection[collection_name] = _metadata_fields(records)

    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        results = self.client.search(
            collection_name=collection_name,
            data=[self.embedding_model.embed_query(query)],
            anns_field=DEFAULT_VECTOR_FIELD,
            limit=top_k,
            output_fields=[DEFAULT_PRIMARY_KEY, "content", "metadata", "source"],
        )
        hits = results[0] if results else []
        return [_hit_to_chunk(hit) for hit in hits]

    def count(self, collection_name: str) -> int:
        if not self.client.has_collection(collection_name):
            return 0
        stats = self.client.get_collection_stats(collection_name)
        return int(stats.get("row_count", 0))

    def list_collections(self) -> list[CollectionInfo]:
        collections = []
        for name in self.client.list_collections():
            collections.append(
                CollectionInfo(
                    name=name,
                    chunk_count=self.count(name),
                    backend="milvus",
                    index_path=None,
                    milvus_uri=self.uri,
                    vector_field=DEFAULT_VECTOR_FIELD,
                    primary_key=DEFAULT_PRIMARY_KEY,
                    metric_type=DEFAULT_METRIC_TYPE,
                    metadata_fields=self._metadata_fields_by_collection.get(name)
                    or self._infer_metadata_fields(name),
                    index_type=DEFAULT_MILVUS_INDEX_TYPE,
                    index_params={"metric_type": DEFAULT_METRIC_TYPE},
                )
            )
        return collections

    def drop_collection(self, collection_name: str) -> CollectionOperationReport:
        if not self.client.has_collection(collection_name):
            return CollectionOperationReport(
                operation="drop",
                collection_name=collection_name,
                backend="milvus",
                succeeded=False,
                error_summary=f"Collection does not exist: {collection_name}",
            )
        chunk_count_before = self.count(collection_name)
        try:
            self.client.drop_collection(collection_name)
            self._metadata_fields_by_collection.pop(collection_name, None)
        except Exception as exc:
            return CollectionOperationReport(
                operation="drop",
                collection_name=collection_name,
                backend="milvus",
                succeeded=False,
                chunk_count_before=chunk_count_before,
                error_summary=f"{type(exc).__name__}: {exc}",
            )
        return CollectionOperationReport(
            operation="drop",
            collection_name=collection_name,
            backend="milvus",
            succeeded=True,
            chunk_count_before=chunk_count_before,
        )

    def _infer_metadata_fields(self, collection_name: str) -> list[str]:
        try:
            rows = self.client.query(
                collection_name=collection_name,
                filter="",
                output_fields=["metadata"],
                limit=1,
            )
        except Exception:
            return []
        return _metadata_fields(rows)


def _metadata_fields(records: list[dict[str, object]]) -> list[str]:
    return sorted(
        {
            key
            for record in records
            for key in dict(record.get("metadata", {})).keys()
            if key != DEFAULT_PRIMARY_KEY
        }
    )


def _hit_to_chunk(hit: dict[str, object]) -> RetrievedChunk:
    entity = dict(hit.get("entity") or hit.get("data") or {})
    metadata = dict(entity.get("metadata") or {})
    return RetrievedChunk(
        chunk_id=str(entity.get(DEFAULT_PRIMARY_KEY, "")),
        content=str(entity.get("content", "")),
        score=float(hit.get("distance", hit.get("score", 0.0))),
        metadata=metadata,
        source=str(entity.get("source") or metadata.get("source", "")),
    )
