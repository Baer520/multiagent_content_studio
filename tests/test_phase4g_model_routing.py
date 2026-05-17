import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import ModelProviderConfig, StudioConfig
from studio.agents.critic import CriticRouter, RulesJudgeProvider
from studio.llms import ModelRouter
from studio.models import RetrievedChunk
from studio.routing import load_model_routing_policy
from studio.studio import ContentStudio


class FakeMessage:
    def __init__(self, content: str):
        self.content = content


class FakeChatModel:
    def __init__(self, response: str):
        self.response = response
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return FakeMessage(self.response)


class Phase4GModelRoutingTests(unittest.TestCase):
    def test_load_model_routing_policy_from_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_dir = root / "config"
            config_dir.mkdir()
            path = config_dir / "models.yaml"
            path.write_text(
                "\n".join(
                    [
                        "defaults:",
                        "  provider_priority:",
                        "    - qwen",
                        "    - deepseek",
                        "  max_budget_usd: 0.75",
                        "nodes:",
                        "  grounded_writer:",
                        "    primary_model: qwen-plus",
                        "    fallback_model: doubao-lite",
                        "    temperature: 0.4",
                        "  critic:",
                        "    primary_model: deepseek-chat",
                        "    fallback_model: rules",
                        "    temperature: 0.0",
                    ]
                ),
                encoding="utf-8",
            )

            policy = load_model_routing_policy(path)

            self.assertEqual(policy.provider_priority, ["qwen", "deepseek"])
            self.assertEqual(policy.max_budget_usd, 0.75)
            self.assertEqual(policy.nodes["grounded_writer"].primary_model, "qwen-plus")
            self.assertEqual(policy.nodes["grounded_writer"].provider, "qwen")
            self.assertEqual(policy.nodes["critic"].provider, "deepseek")

    def test_node_routing_writer_uses_grounded_writer_model(self):
        chunk = RetrievedChunk(
            chunk_id="c1",
            content="Qwen writes grounded drafts.",
            score=1.0,
            metadata={"source": "note.md"},
            source="note.md",
        )
        response = json.dumps(
            {
                "article": "# Qwen\n\nQwen writes grounded drafts. [C1]",
                "citations": [
                    {
                        "citation_id": "C1",
                        "chunk_id": "c1",
                        "claim": "Qwen writes grounded drafts.",
                        "source": "note.md",
                        "evidence_text": "Qwen writes grounded drafts.",
                    }
                ],
            }
        )
        config = StudioConfig(
            root_dir=".",
            index_dir="data/indexes",
            model_routing_mode="node",
            model_routing_config=Path("config/models.yaml"),
            model_providers={
                "qwen": ModelProviderConfig(base_url="https://qwen.example/v1", api_key="secret")
            },
        )

        with patch("langchain_openai.ChatOpenAI", return_value=FakeChatModel(response)) as chat_cls:
            router = ModelRouter(config, node_name="grounded_writer")
            article, citations = router.generate_article("Qwen", [chunk])

        self.assertIn("Qwen writes grounded drafts", article)
        self.assertEqual(citations[0].chunk_id, "c1")
        _, kwargs = chat_cls.call_args
        self.assertEqual(kwargs["model"], "qwen-plus")
        self.assertEqual(router.last_call.provider, "qwen")
        self.assertEqual(router.last_call.model, "qwen-plus")

    def test_node_routing_critic_uses_deepseek_or_falls_back_to_rules_without_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_dir = root / "config"
            config_dir.mkdir()
            path = config_dir / "models.yaml"
            path.write_text(
                "\n".join(
                    [
                        "defaults:",
                        "  max_budget_usd: 0.25",
                        "nodes:",
                        "  critic:",
                        "    primary_model: deepseek-chat",
                    ]
                ),
                encoding="utf-8",
            )
            config = StudioConfig(
                root_dir=root,
                index_dir=root / "indexes",
                model_routing_mode="node",
                model_routing_config=path,
                model_providers={
                    "deepseek": ModelProviderConfig(base_url="https://deepseek.example/v1", api_key="secret")
                },
            )

            with patch("studio.agents.critic.DeepSeekJudgeProvider") as provider_cls:
                router = CriticRouter(config)

            provider_cls.assert_called_once()
            _, kwargs = provider_cls.call_args
            self.assertEqual(kwargs["model_name"], "deepseek-chat")
            self.assertEqual(kwargs["api_key"], "secret")
            self.assertIs(router.provider, provider_cls.return_value)

            fallback_router = CriticRouter(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    model_routing_mode="node",
                    model_routing_config=path,
                    model_providers={
                        "deepseek": ModelProviderConfig(base_url="https://deepseek.example/v1", api_key=None)
                    },
                )
            )

            self.assertIsInstance(fallback_router.provider, RulesJudgeProvider)

    def test_create_persists_routing_and_budget_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs"
            docs.mkdir()
            (docs / "note.md").write_text(
                "# LangGraph\n\nLangGraph coordinates stateful workflows.",
                encoding="utf-8",
            )
            config_dir = root / "config"
            config_dir.mkdir()
            (config_dir / "models.yaml").write_text(
                "\n".join(
                    [
                        "defaults:",
                        "  provider_priority:",
                        "    - local",
                        "  max_budget_usd: 0.25",
                        "nodes:",
                        "  grounded_writer:",
                        "    primary_model: deterministic-fallback",
                        "  critic:",
                        "    primary_model: deterministic-rules",
                        "  query_planner:",
                        "    primary_model: deterministic-rules",
                        "  context_grader:",
                        "    primary_model: deterministic-rules",
                    ]
                ),
                encoding="utf-8",
            )
            studio = ContentStudio(
                StudioConfig(
                    root_dir=root,
                    index_dir=root / "indexes",
                    runs_dir=root / "runs",
                    model_routing_mode="node",
                    model_routing_config=config_dir / "models.yaml",
                    trace_mode="metadata_only",
                )
            )
            studio.ingest_documents(docs, "notes")

            result = studio.create_article("LangGraph workflows", "notes")
            status = studio.get_status(str(result.task_id))
            exported = studio.export_article(str(result.task_id), "json")

            self.assertEqual(result.routing_summary.mode, "node")
            self.assertEqual(result.budget_summary.max_budget_usd, 0.25)
            self.assertTrue(result.budget_summary.within_budget)
            self.assertIn("grounded_writer", [route.node for route in result.routing_summary.routes])
            self.assertIn("query_planner", [route.node for route in result.routing_summary.routes])
            self.assertEqual(status["routing"]["mode"], "node")
            self.assertEqual(status["budget"]["max_budget_usd"], 0.25)
            self.assertEqual(exported["routing_summary"]["mode"], "node")
            self.assertEqual(exported["budget_summary"]["estimated_cost_usd"], 0.0)
            self.assertNotIn("LangGraph coordinates", str(exported["routing_summary"]))


if __name__ == "__main__":
    unittest.main()
