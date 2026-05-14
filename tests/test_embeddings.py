import unittest

from studio.embeddings import BgeEmbeddingModel


class FakeLangChainEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class BgeEmbeddingModelTests(unittest.TestCase):
    def test_wraps_langchain_bge_embedding_interface(self):
        model = BgeEmbeddingModel(
            embeddings=FakeLangChainEmbeddings(),
            model_name="BAAI/bge-large-zh-v1.5",
            dimension=1024,
        )

        self.assertEqual(model.model_name, "BAAI/bge-large-zh-v1.5")
        self.assertEqual(model.dimension, 1024)
        self.assertEqual(model.embed_query("检索"), [2.0, 1.0])
        self.assertEqual(model.embed_documents(["RAG", "Milvus"]), [[3.0, 1.0], [6.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
