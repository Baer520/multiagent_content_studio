import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import StudioConfig
from studio.vectorstores import LocalMilvusLikeStore, build_vector_store


class VectorStoreFactoryTests(unittest.TestCase):
    def test_builds_local_store_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = StudioConfig(root_dir=Path(tmp), index_dir=Path(tmp) / "indexes")

            store = build_vector_store(config)

            self.assertIsInstance(store, LocalMilvusLikeStore)

    def test_builds_milvus_store_from_config(self):
        config = StudioConfig(
            root_dir=Path("."),
            index_dir=Path("data/indexes"),
            vector_store_backend="milvus",
            milvus_uri="http://milvus.example:19530",
            embedding_model_name="BAAI/bge-small-zh-v1.5",
            embedding_dimension=512,
        )

        with (
            patch("studio.vectorstores.factory.BgeEmbeddingModel.create") as create_embedding,
            patch("studio.vectorstores.factory.MilvusVectorStore") as milvus_store,
        ):
            create_embedding.return_value = type("Embedding", (), {"dimension": 512})()
            store = build_vector_store(config)

        self.assertIs(store, milvus_store.return_value)
        create_embedding.assert_called_once_with(
            model_name="BAAI/bge-small-zh-v1.5",
            dimension=512,
        )
        milvus_store.assert_called_once_with(
            uri="http://milvus.example:19530",
            embedding_model=create_embedding.return_value,
        )

    def test_milvus_backend_requires_uri_model_and_dimension(self):
        config = StudioConfig(
            root_dir=Path("."),
            index_dir=Path("data/indexes"),
            vector_store_backend="milvus",
        )

        with self.assertRaisesRegex(ValueError, "MILVUS_URI"):
            build_vector_store(config)


if __name__ == "__main__":
    unittest.main()
