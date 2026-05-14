import unittest

from studio.models import RetrievedChunk
from studio.retrieval.retriever import Retriever


class RecordingStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def search(self, collection_name: str, query: str, top_k: int = 5):
        self.calls.append((collection_name, query, top_k))
        return self.chunks[:top_k]


class FakeReranker:
    def __init__(self):
        self.calls = []

    def rerank(self, query, chunks, top_n):
        self.calls.append((query, chunks, top_n))
        return type(
            "Result",
            (),
            {
                "chunks": list(reversed(chunks))[:top_n],
                "summary": type(
                    "Summary",
                    (),
                    {
                        "provider": "fake",
                        "model": "fake-reranker",
                        "candidate_count": len(chunks),
                        "returned_count": top_n,
                        "latency_ms": 0,
                        "fallback_used": False,
                        "error_summary": None,
                    },
                )(),
            },
        )()


class RetrieverRerankTests(unittest.TestCase):
    def test_retriever_expands_candidate_count_and_records_summary_when_reranker_enabled(self):
        chunks = [
            RetrievedChunk("c1", "one", 0.1, {}, "a.md"),
            RetrievedChunk("c2", "two", 0.2, {}, "b.md"),
            RetrievedChunk("c3", "three", 0.3, {}, "c.md"),
            RetrievedChunk("c4", "four", 0.4, {}, "d.md"),
        ]
        store = RecordingStore(chunks)
        reranker = FakeReranker()
        retriever = Retriever(store, top_k=2, reranker=reranker, candidate_multiplier=3, reranker_top_n=2)

        result = retriever.retrieve("notes", "query")

        self.assertEqual(store.calls, [("notes", "query", 6)])
        self.assertEqual([chunk.chunk_id for chunk in result], ["c4", "c3"])
        self.assertEqual(reranker.calls[0][2], 2)
        self.assertEqual(retriever.last_rerank_summary.provider, "fake")


if __name__ == "__main__":
    unittest.main()
