import unittest

from langchain_core.documents import Document

from studio.vectorstores import MilvusVectorStore


class TinyEmbeddingModel:
    dimension = 3

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(text.count("a")), float(text.count("b")), float(len(text))]


class FakeMilvusClient:
    def __init__(self):
        self.collections: dict[str, dict[str, object]] = {}
        self.created = []
        self.inserted = []
        self.flushed = []
        self.dropped = []

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, **kwargs):
        self.created.append(kwargs)
        self.collections[kwargs["collection_name"]] = {"rows": [], "schema": kwargs}

    def insert(self, collection_name: str, data: list[dict[str, object]]):
        self.inserted.append((collection_name, data))
        self.collections[collection_name]["rows"].extend(data)

    def flush(self, collection_name: str):
        self.flushed.append(collection_name)

    def search(self, **kwargs):
        rows = self.collections[kwargs["collection_name"]]["rows"]
        query_vector = kwargs["data"][0]

        def score(row):
            return sum(left * right for left, right in zip(query_vector, row["embedding"]))

        ranked = sorted(rows, key=score, reverse=True)[: kwargs["limit"]]
        return [[{"distance": score(row), "entity": row} for row in ranked]]

    def list_collections(self) -> list[str]:
        return sorted(self.collections)

    def get_collection_stats(self, collection_name: str) -> dict[str, object]:
        return {"row_count": len(self.collections[collection_name]["rows"])}

    def query(self, collection_name: str, filter: str, output_fields: list[str], limit: int):
        return self.collections[collection_name]["rows"][:limit]

    def drop_collection(self, collection_name: str):
        self.dropped.append(collection_name)
        self.collections.pop(collection_name, None)


class MilvusVectorStoreTests(unittest.TestCase):
    def test_upsert_documents_creates_collection_and_inserts_embeddings(self):
        client = FakeMilvusClient()
        store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )

        store.upsert_documents(
            "notes",
            [
                Document(
                    page_content="aaa",
                    metadata={"chunk_id": "c1", "source": "a.md", "section": "Intro"},
                )
            ],
        )

        self.assertEqual(client.created[0]["collection_name"], "notes")
        self.assertEqual(client.created[0]["dimension"], 3)
        self.assertEqual(client.created[0]["primary_field_name"], "chunk_id")
        self.assertEqual(client.created[0]["vector_field_name"], "embedding")
        self.assertEqual(client.created[0]["metric_type"], "COSINE")
        self.assertEqual(client.inserted[0][1][0]["chunk_id"], "c1")
        self.assertEqual(client.inserted[0][1][0]["embedding"], [3.0, 0.0, 3.0])
        self.assertEqual(client.inserted[0][1][0]["metadata"]["section"], "Intro")
        self.assertEqual(client.flushed, ["notes"])

    def test_search_returns_retrieved_chunks_from_milvus_hits(self):
        client = FakeMilvusClient()
        store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )
        store.upsert_documents(
            "notes",
            [
                Document(
                    page_content="aaa",
                    metadata={"chunk_id": "c1", "source": "a.md"},
                ),
                Document(
                    page_content="bbb",
                    metadata={"chunk_id": "c2", "source": "b.md"},
                ),
            ],
        )

        chunks = store.search("notes", "aa", top_k=1)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "c1")
        self.assertEqual(chunks[0].content, "aaa")
        self.assertEqual(chunks[0].source, "a.md")
        self.assertGreater(chunks[0].score, 0)

    def test_pdf_metadata_survives_milvus_insert_and_search(self):
        client = FakeMilvusClient()
        store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )
        store.upsert_documents(
            "pdfs",
            [
                Document(
                    page_content="aaa pdf metadata",
                    metadata={
                        "chunk_id": "paper_2_0_0",
                        "source": "paper.pdf",
                        "title": "paper",
                        "file_type": ".pdf",
                        "page": 2,
                        "section": "Executive Summary",
                    },
                )
            ],
        )

        chunks = store.search("pdfs", "aaa", top_k=1)

        self.assertEqual(chunks[0].metadata["file_type"], ".pdf")
        self.assertEqual(chunks[0].metadata["page"], 2)
        self.assertEqual(chunks[0].metadata["section"], "Executive Summary")

    def test_list_collections_reports_milvus_metadata(self):
        client = FakeMilvusClient()
        store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )
        store.upsert_documents(
            "notes",
            [
                Document(
                    page_content="aaa",
                    metadata={"chunk_id": "c1", "source": "a.md", "section": "Intro"},
                )
            ],
        )

        collections = store.list_collections()

        self.assertEqual(collections[0].name, "notes")
        self.assertEqual(collections[0].chunk_count, 1)
        self.assertEqual(collections[0].backend, "milvus")
        self.assertIsNone(collections[0].index_path)
        self.assertEqual(collections[0].milvus_uri, "./milvus.db")
        self.assertEqual(collections[0].index_type, "AUTOINDEX")
        self.assertEqual(collections[0].index_params, {"metric_type": "COSINE"})
        self.assertEqual(collections[0].metadata_fields, ["section", "source"])

    def test_list_collections_infers_metadata_fields_without_memory_cache(self):
        client = FakeMilvusClient()
        first_store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )
        first_store.upsert_documents(
            "notes",
            [
                Document(
                    page_content="aaa",
                    metadata={"chunk_id": "c1", "source": "a.md", "section": "Intro"},
                )
            ],
        )
        second_store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )

        collections = second_store.list_collections()

        self.assertEqual(collections[0].metadata_fields, ["section", "source"])

    def test_drop_collection_calls_milvus_and_reports_count(self):
        client = FakeMilvusClient()
        store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )
        store.upsert_documents(
            "notes",
            [
                Document(
                    page_content="aaa",
                    metadata={"chunk_id": "c1", "source": "a.md", "section": "Intro"},
                )
            ],
        )

        report = store.drop_collection("notes")

        self.assertTrue(report.succeeded)
        self.assertEqual(report.operation, "drop")
        self.assertEqual(report.collection_name, "notes")
        self.assertEqual(report.backend, "milvus")
        self.assertEqual(report.chunk_count_before, 1)
        self.assertEqual(client.dropped, ["notes"])
        self.assertEqual(store.list_collections(), [])

    def test_drop_missing_collection_reports_failure(self):
        client = FakeMilvusClient()
        store = MilvusVectorStore(
            uri="./milvus.db",
            embedding_model=TinyEmbeddingModel(),
            client=client,
        )

        report = store.drop_collection("missing")

        self.assertFalse(report.succeeded)
        self.assertEqual(report.error_summary, "Collection does not exist: missing")
        self.assertEqual(client.dropped, [])


if __name__ == "__main__":
    unittest.main()
