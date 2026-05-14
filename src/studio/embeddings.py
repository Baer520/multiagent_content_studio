from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LangChainEmbeddings(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


@dataclass(frozen=True)
class BgeEmbeddingModel:
    embeddings: LangChainEmbeddings
    model_name: str
    dimension: int

    @classmethod
    def create(
        cls,
        model_name: str,
        dimension: int,
    ) -> "BgeEmbeddingModel":
        from langchain_huggingface import HuggingFaceEmbeddings

        return cls(
            embeddings=HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            ),
            model_name=model_name,
            dimension=dimension,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings.embed_query(text)
