import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.runnables import Runnable

from studio.llms import ModelRouter
from studio.llms.providers import LocalDraftProvider
from studio.models import RetrievedChunk
from studio.retrieval import Retriever
from studio.vectorstores import LocalMilvusLikeStore


class LangChainBoundaryTests(unittest.TestCase):
    def test_local_draft_provider_is_runnable(self):
        provider = LocalDraftProvider()
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="LangChain uses Runnable interfaces for composable LLM calls.",
            score=1.0,
            metadata={"source": "note.md"},
            source="note.md",
        )

        article, citations = provider.invoke({"topic": "LangChain boundaries", "chunks": [chunk]})

        self.assertIsInstance(provider, Runnable)
        self.assertIn("# LangChain boundaries", article)
        self.assertEqual(citations[0].chunk_id, "c1")

    def test_model_router_invokes_runnable_provider(self):
        router = ModelRouter()
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="Phase 1 keeps deterministic local generation for stable tests.",
            score=1.0,
            metadata={"source": "note.md"},
            source="note.md",
        )

        article, citations = router.invoke({"topic": "Phase 1", "chunks": [chunk]})

        self.assertIsInstance(router, Runnable)
        self.assertIn("# Phase 1", article)
        self.assertEqual(len(citations), 1)

    def test_retriever_keeps_existing_behavior_through_runnable_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMilvusLikeStore(Path(tmp))
            store.upsert_documents(
                "notes",
                [
                    Document(
                        page_content="LangGraph coordinates stateful workflow nodes.",
                        metadata={"chunk_id": "c1", "source": "note.md"},
                    )
                ],
            )
            retriever = Retriever(store, top_k=3)

            chunks = retriever.invoke({"collection_name": "notes", "query": "LangGraph workflow"})

            self.assertIsInstance(retriever, Runnable)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].chunk_id, "c1")


if __name__ == "__main__":
    unittest.main()
