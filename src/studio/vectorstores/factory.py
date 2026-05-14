from __future__ import annotations

from studio.config import StudioConfig
from studio.embeddings import BgeEmbeddingModel
from studio.vectorstores.milvus_store import LocalMilvusLikeStore, MilvusVectorStore


def build_vector_store(config: StudioConfig) -> LocalMilvusLikeStore | MilvusVectorStore:
    backend = config.vector_store_backend.lower()
    if backend == "local":
        return LocalMilvusLikeStore(config.index_dir)
    if backend == "milvus":
        _require_milvus_config(config)
        embedding = BgeEmbeddingModel.create(
            model_name=str(config.embedding_model_name),
            dimension=int(config.embedding_dimension),
        )
        return MilvusVectorStore(uri=str(config.milvus_uri), embedding_model=embedding)
    raise ValueError(f"Unsupported VECTOR_STORE_BACKEND: {config.vector_store_backend}")


def _require_milvus_config(config: StudioConfig) -> None:
    missing = []
    if not config.milvus_uri:
        missing.append("MILVUS_URI")
    if not config.embedding_model_name:
        missing.append("EMBEDDING_MODEL_NAME")
    if not config.embedding_dimension:
        missing.append("EMBEDDING_DIMENSION")
    if missing:
        raise ValueError(f"Missing required Milvus configuration: {', '.join(missing)}")
