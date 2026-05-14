import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from studio.config import StudioConfig
from studio.graph import run_agentic_graph
from studio.llms import ModelRouter
from studio.models import RetrievedChunk
from studio.retrieval import Retriever
from studio.studio import ContentStudio
from studio.vectorstores import LocalMilvusLikeStore


class AlwaysEmptyStore:
    def __init__(self):
        self.queries: list[str] = []

    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self.queries.append(query)
        return []


class DuplicateStore:
    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="same",
                content=f"{query} explains LangGraph stateful workflows.",
                score=0.4,
                metadata={"source": "note.md"},
                source="note.md",
            ),
            RetrievedChunk(
                chunk_id="same",
                content=f"{query} explains LangGraph stateful workflows with stronger score.",
                score=0.9,
                metadata={"source": "note.md"},
                source="note.md",
            )
        ]


class AgenticGraphTests(unittest.TestCase):
    def test_agentic_graph_stops_after_one_iteration_when_context_is_sufficient(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMilvusLikeStore(Path(tmp))
            store.upsert_documents(
                "notes",
                [
                    Document(
                        page_content="LangGraph coordinates stateful agent workflows.",
                        metadata={"chunk_id": "c1", "source": "note.md"},
                    )
                ],
            )
            retriever = Retriever(store, top_k=3)

            result = run_agentic_graph(
                "LangGraph workflows",
                "notes",
                retriever,
                ModelRouter(),
                max_iterations=2,
            )

            self.assertTrue(result.citation_passed)
            self.assertIsNotNone(result.agentic_loop_summary)
            self.assertEqual(result.agentic_loop_summary.iterations, 1)
            self.assertEqual(result.agentic_loop_summary.stop_reason, "context_sufficient")
            self.assertFalse(result.agentic_loop_summary.needs_more_retrieval)

    def test_agentic_graph_replans_until_max_iterations_when_context_is_missing(self):
        store = AlwaysEmptyStore()
        retriever = Retriever(store, top_k=3)

        result = run_agentic_graph(
            "LangGraph workflows",
            "notes",
            retriever,
            ModelRouter(),
            max_iterations=2,
        )

        self.assertGreater(len(store.queries), 1)
        self.assertIn("LangGraph workflows context", store.queries)
        self.assertIsNotNone(result.agentic_loop_summary)
        self.assertEqual(result.agentic_loop_summary.iterations, 2)
        self.assertEqual(result.agentic_loop_summary.stop_reason, "max_iterations")
        self.assertGreaterEqual(result.agentic_loop_summary.query_count, 2)

    def test_agentic_graph_deduplicates_retrieved_chunks_by_chunk_id(self):
        retriever = Retriever(DuplicateStore(), top_k=3)

        result = run_agentic_graph(
            "first",
            "notes",
            retriever,
            ModelRouter(),
            max_iterations=2,
        )

        self.assertEqual([chunk.chunk_id for chunk in result.retrieved_chunks], ["same"])
        self.assertEqual(result.retrieved_chunks[0].score, 0.9)


class AgenticWorkflowTests(unittest.TestCase):
    def test_create_article_keeps_mvp_mode_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            studio = ContentStudio(StudioConfig(root_dir=root, index_dir=root / "indexes"))
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")

            self.assertIsNone(result.agentic_loop_summary)

    def test_create_article_uses_agentic_mode_and_persists_loop_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful agent workflows.",
                encoding="utf-8",
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    graph_mode="agentic",
                    max_retrieval_iterations=2,
                    trace_mode="metadata_only",
                )
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")
            status = studio.get_status(str(result.task_id))
            exported = studio.export_article(str(result.task_id), "json")

            self.assertIsNotNone(result.agentic_loop_summary)
            self.assertEqual(status["agentic_loop"]["stop_reason"], "context_sufficient")
            self.assertEqual(exported["agentic_loop_summary"]["stop_reason"], "context_sufficient")
            self.assertEqual(
                [event.step for event in result.trace_events],
                ["plan", "retrieve", "grade", "write", "judge"],
            )
            self.assertNotIn("LangGraph coordinates", str(exported["retrieved_chunks"]))


if __name__ == "__main__":
    unittest.main()
