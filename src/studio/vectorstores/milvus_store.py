from __future__ import annotations

import json
import math
import re
from pathlib import Path

from langchain_core.documents import Document

from studio.models.schemas import RetrievedChunk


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
