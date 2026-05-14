import unittest

from studio.models import RetrievedChunk
from studio.retrieval.reranker import BgeReranker, RerankerResult, identity_rerank


class FakeCrossEncoder:
    def __init__(self, scores: list[float] | Exception):
        self.scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(pairs)
        if isinstance(self.scores, Exception):
            raise self.scores
        return self.scores


class RerankerTests(unittest.TestCase):
    def test_identity_rerank_preserves_score_order_with_summary(self):
        chunks = [
            RetrievedChunk("low", "low", 0.1, {}, "a.md"),
            RetrievedChunk("high", "high", 0.9, {}, "b.md"),
        ]

        result = identity_rerank("query", chunks, top_n=2)

        self.assertIsInstance(result, RerankerResult)
        self.assertEqual([chunk.chunk_id for chunk in result.chunks], ["high", "low"])
        self.assertEqual(result.summary.provider, "none")
        self.assertEqual(result.summary.candidate_count, 2)
        self.assertEqual(result.summary.returned_count, 2)

    def test_bge_reranker_orders_chunks_by_cross_encoder_scores(self):
        chunks = [
            RetrievedChunk("first", "less relevant", 0.1, {}, "a.md"),
            RetrievedChunk("second", "more relevant", 0.2, {}, "b.md"),
        ]
        model = FakeCrossEncoder([0.2, 0.9])
        reranker = BgeReranker(model_name="BAAI/bge-reranker-base", cross_encoder=model)

        result = reranker.rerank("query text", chunks, top_n=1)

        self.assertEqual([chunk.chunk_id for chunk in result.chunks], ["second"])
        self.assertEqual(model.calls[0], [["query text", "less relevant"], ["query text", "more relevant"]])
        self.assertEqual(result.summary.provider, "bge")
        self.assertEqual(result.summary.model, "BAAI/bge-reranker-base")
        self.assertFalse(result.summary.fallback_used)

    def test_bge_reranker_falls_back_to_identity_on_error_without_leaking_inputs(self):
        chunks = [
            RetrievedChunk("first", "secret raw chunk", 0.1, {}, "a.md"),
            RetrievedChunk("second", "public chunk", 0.9, {}, "b.md"),
        ]
        reranker = BgeReranker(
            model_name="BAAI/bge-reranker-base",
            cross_encoder=FakeCrossEncoder(RuntimeError("boom with query secret")),
        )

        result = reranker.rerank("private query", chunks, top_n=2)

        self.assertEqual([chunk.chunk_id for chunk in result.chunks], ["second", "first"])
        self.assertTrue(result.summary.fallback_used)
        self.assertEqual(result.summary.provider, "bge")
        self.assertIn("RuntimeError", result.summary.error_summary)
        self.assertNotIn("private query", result.summary.error_summary)
        self.assertNotIn("secret raw chunk", result.summary.error_summary)


if __name__ == "__main__":
    unittest.main()
