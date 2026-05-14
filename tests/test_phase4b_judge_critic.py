import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.agents.citation_verifier import build_citation_report
from studio.agents.critic import CriticRouter, DeepSeekJudgeProvider
from studio.config import ModelProviderConfig, StudioConfig
from studio.models import Citation, RetrievedChunk
from studio.retrieval.graders import grade_context
from studio.studio import ContentStudio


class FakeMessage:
    def __init__(self, content: str):
        self.content = content


class FakeChatModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeMessage(response)


def _quality_inputs():
    chunk = RetrievedChunk(
        chunk_id="c1",
        content="LangGraph coordinates stateful workflows.",
        score=0.9,
        metadata={"source": "note.md"},
        source="note.md",
    )
    citation = Citation(
        citation_id="C1",
        chunk_id="c1",
        claim="LangGraph coordinates stateful workflows.",
        source="note.md",
        evidence_text="stateful workflows",
    )
    citation_report = build_citation_report([citation], [chunk])
    context_grade = grade_context("LangGraph workflows", [chunk], [citation])
    return "# Article\n\nLangGraph coordinates stateful workflows.", [citation], [chunk], citation_report, context_grade


class JudgeCriticTests(unittest.TestCase):
    def test_rules_critic_keeps_deterministic_quality_report(self):
        article, citations, chunks, citation_report, context_grade = _quality_inputs()
        router = CriticRouter(StudioConfig(root_dir=".", index_dir="data/indexes"))

        quality, summary = router.judge(article, citations, chunks, citation_report, context_grade)

        self.assertEqual(quality.next_action, "ready")
        self.assertEqual(summary.provider, "rules")
        self.assertEqual(summary.model, "deterministic-rules")
        self.assertFalse(summary.fallback_used)

    def test_deepseek_judge_provider_parses_structured_quality_report(self):
        article, citations, chunks, citation_report, context_grade = _quality_inputs()
        chat = FakeChatModel(
            [
                json.dumps(
                    {
                        "scores": {
                            "retrieval_relevance": 92,
                            "context_coverage": 88,
                            "faithfulness": 95,
                            "citation_accuracy": 100,
                            "readability": 84,
                            "overall": 92,
                        },
                        "rewrite_required": False,
                        "next_action": "ready",
                        "summary": "Judge checks passed.",
                    }
                )
            ]
        )
        provider = DeepSeekJudgeProvider(
            model_name="deepseek-chat",
            base_url="https://deepseek.example/v1",
            api_key="secret",
            max_retries=2,
            chat_model=chat,
        )

        quality, summary = provider.judge(article, citations, chunks, citation_report, context_grade)

        self.assertEqual(quality.scores.overall, 92)
        self.assertEqual(quality.summary, "Judge checks passed.")
        self.assertEqual(summary.provider, "deepseek")
        self.assertEqual(summary.model, "deepseek-chat")
        self.assertFalse(summary.fallback_used)
        self.assertNotIn("secret", str(summary))
        self.assertNotIn("LangGraph coordinates", str(summary))

    def test_deepseek_judge_retries_then_falls_back_to_rules(self):
        article, citations, chunks, citation_report, context_grade = _quality_inputs()
        chat = FakeChatModel(["not json", "still bad", "bad again"])
        provider = DeepSeekJudgeProvider(
            model_name="deepseek-chat",
            base_url="https://deepseek.example/v1",
            api_key="secret",
            max_retries=2,
            chat_model=chat,
        )

        quality, summary = provider.judge(article, citations, chunks, citation_report, context_grade)

        self.assertEqual(quality.next_action, "ready")
        self.assertEqual(len(chat.calls), 3)
        self.assertTrue(summary.fallback_used)
        self.assertEqual(summary.retry_count, 2)
        self.assertIn("parse", summary.error_summary.lower())

    def test_critic_router_uses_deepseek_when_configured(self):
        config = StudioConfig(
            root_dir=".",
            index_dir="data/indexes",
            critic_provider="deepseek",
            critic_model_name="deepseek-chat",
            critic_max_retries=2,
            model_providers={
                "deepseek": ModelProviderConfig(
                    base_url="https://deepseek.example/v1",
                    api_key="secret",
                )
            },
        )

        with patch("studio.agents.critic.DeepSeekJudgeProvider") as provider_cls:
            provider = provider_cls.return_value
            provider.judge.return_value = (None, None)
            router = CriticRouter(config)

        provider_cls.assert_called_once()
        _, kwargs = provider_cls.call_args
        self.assertEqual(kwargs["model_name"], "deepseek-chat")
        self.assertEqual(kwargs["base_url"], "https://deepseek.example/v1")
        self.assertEqual(kwargs["api_key"], "secret")
        self.assertEqual(kwargs["max_retries"], 2)
        self.assertIs(router.provider, provider)

    def test_workflow_persists_judge_summary_without_chunk_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful workflows.",
                encoding="utf-8",
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    trace_mode="metadata_only",
                    critic_provider="rules",
                )
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")
            status = studio.get_status(str(result.task_id))
            exported = studio.export_article(str(result.task_id), "json")
            markdown = studio.export_article(str(result.task_id), "markdown")

            self.assertEqual(result.judge_summary.provider, "rules")
            self.assertEqual(status["judge"]["provider"], "rules")
            self.assertEqual(exported["judge_summary"]["provider"], "rules")
            self.assertIn("judge", [event.step for event in result.trace_events])
            self.assertNotIn("LangGraph coordinates", str(exported["retrieved_chunks"]))
            self.assertNotIn("raw judge", markdown.lower())


if __name__ == "__main__":
    unittest.main()
