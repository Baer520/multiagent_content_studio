import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.config import StudioConfig


class ConfigEnvTests(unittest.TestCase):
    def test_default_loads_external_service_settings_from_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "\n".join(
                    [
                        "MILVUS_URI=http://localhost:19530",
                        "EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5",
                        "EMBEDDING_DIMENSION=512",
                        "VECTOR_STORE_BACKEND=milvus",
                        "SMOKE_COLLECTION_NAME=phase2_env_smoke",
                        "DEEPSEEK_BASE_URL=https://api.deepseek.example/v1",
                        "DEEPSEEK_API_KEY=deepseek-secret",
                        "QWEN_BASE_URL=https://dashscope.example/compatible-mode/v1",
                        "QWEN_API_KEY=qwen-secret",
                        "QWEN_MODEL_NAME=qwen-plus",
                        "DOUBAO_BASE_URL=https://doubao.example/v1",
                        "DOUBAO_API_KEY=doubao-secret",
                        "DOUBAO_MODEL_NAME=doubao-lite",
                        "MODEL_PROVIDER=deepseek",
                        "DEEPSEEK_MODEL_NAME=deepseek-chat",
                        "MODEL_MAX_RETRIES=2",
                        "RUNS_DIR=data/runs",
                        "TRACE_MODE=metadata_only",
                        "LANGSMITH_TRACING=true",
                        "LANGSMITH_EVALUATION=true",
                        "LANGSMITH_API_KEY=langsmith-secret",
                        "LANGSMITH_PROJECT=phase4e-project",
                        "LANGSMITH_DATASET_NAME=phase4i-dataset",
                        "LANGSMITH_ENDPOINT=https://smith.example/api",
                        "RERANKER_PROVIDER=bge",
                        "RERANKER_MODEL_NAME=BAAI/bge-reranker-base",
                        "RERANKER_TOP_N=4",
                        "RERANKER_CANDIDATE_MULTIPLIER=3",
                        "CHUNKING_STRATEGY=semantic",
                        "GRAPH_MODE=agentic",
                        "MAX_RETRIEVAL_ITERATIONS=3",
                        "MCP_TOOLS_MODE=metadata_only",
                        "MCP_SERVER_URL=http://mcp.example/tools",
                        "MCP_ALLOWED_TOOLS=resolve_source_metadata,other_tool",
                        "MCP_TIMEOUT_SECONDS=7",
                        "CRITIC_PROVIDER=deepseek",
                        "CRITIC_MODEL_NAME=deepseek-chat",
                        "CRITIC_MAX_RETRIES=3",
                        "MODEL_ROUTING_MODE=node",
                        "MODEL_ROUTING_CONFIG=config/models.yaml",
                    ]
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertEqual(config.milvus_uri, "http://localhost:19530")
            self.assertEqual(config.embedding_model_name, "BAAI/bge-small-zh-v1.5")
            self.assertEqual(config.embedding_dimension, 512)
            self.assertEqual(config.vector_store_backend, "milvus")
            self.assertEqual(config.smoke_collection_name, "phase2_env_smoke")
            self.assertEqual(config.model_providers["deepseek"].base_url, "https://api.deepseek.example/v1")
            self.assertEqual(config.model_providers["deepseek"].api_key, "deepseek-secret")
            self.assertEqual(
                config.model_providers["qwen"].base_url,
                "https://dashscope.example/compatible-mode/v1",
            )
            self.assertEqual(config.model_providers["qwen"].api_key, "qwen-secret")
            self.assertEqual(config.qwen_model_name, "qwen-plus")
            self.assertEqual(config.model_providers["doubao"].base_url, "https://doubao.example/v1")
            self.assertEqual(config.model_providers["doubao"].api_key, "doubao-secret")
            self.assertEqual(config.doubao_model_name, "doubao-lite")
            self.assertEqual(config.model_provider, "deepseek")
            self.assertEqual(config.deepseek_model_name, "deepseek-chat")
            self.assertEqual(config.model_max_retries, 2)
            self.assertEqual(config.runs_dir, root / "data" / "runs")
            self.assertEqual(config.trace_mode, "metadata_only")
            self.assertTrue(config.langsmith_tracing)
            self.assertTrue(config.langsmith_evaluation)
            self.assertEqual(config.langsmith_api_key, "langsmith-secret")
            self.assertEqual(config.langsmith_project, "phase4e-project")
            self.assertEqual(config.langsmith_dataset_name, "phase4i-dataset")
            self.assertEqual(config.langsmith_endpoint, "https://smith.example/api")
            self.assertEqual(config.reranker_provider, "bge")
            self.assertEqual(config.reranker_model_name, "BAAI/bge-reranker-base")
            self.assertEqual(config.reranker_top_n, 4)
            self.assertEqual(config.reranker_candidate_multiplier, 3)
            self.assertEqual(config.chunking_strategy, "semantic")
            self.assertEqual(config.graph_mode, "agentic")
            self.assertEqual(config.max_retrieval_iterations, 3)
            self.assertEqual(config.mcp_tools_mode, "metadata_only")
            self.assertEqual(config.mcp_server_url, "http://mcp.example/tools")
            self.assertEqual(config.mcp_allowed_tools, ["resolve_source_metadata", "other_tool"])
            self.assertEqual(config.mcp_timeout_seconds, 7)
            self.assertEqual(config.critic_provider, "deepseek")
            self.assertEqual(config.critic_model_name, "deepseek-chat")
            self.assertEqual(config.critic_max_retries, 3)
            self.assertEqual(config.model_routing_mode, "node")
            self.assertEqual(config.model_routing_config, root / "config" / "models.yaml")

    def test_environment_variables_override_dotenv_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "MILVUS_URI=http://from-dotenv:19530\nEMBEDDING_DIMENSION=512\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"MILVUS_URI": "http://from-env:19530", "EMBEDDING_DIMENSION": "1024"},
                clear=True,
            ):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertEqual(config.milvus_uri, "http://from-env:19530")
            self.assertEqual(config.embedding_dimension, 1024)

    def test_environment_variables_override_writer_model_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "QWEN_MODEL_NAME=qwen-from-dotenv\nDOUBAO_MODEL_NAME=doubao-from-dotenv\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "QWEN_MODEL_NAME": "qwen-from-env",
                    "DOUBAO_MODEL_NAME": "doubao-from-env",
                },
                clear=True,
            ):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertEqual(config.qwen_model_name, "qwen-from-env")
            self.assertEqual(config.doubao_model_name, "doubao-from-env")

    def test_environment_variables_override_model_routing_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "MODEL_ROUTING_MODE=global\nMODEL_ROUTING_CONFIG=config/from-dotenv.yaml\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "MODEL_ROUTING_MODE": "node",
                    "MODEL_ROUTING_CONFIG": "config/from-env.yaml",
                },
                clear=True,
            ):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertEqual(config.model_routing_mode, "node")
            self.assertEqual(config.model_routing_config, root / "config" / "from-env.yaml")

    def test_mcp_tools_mode_defaults_to_off_and_env_overrides_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "\n".join(
                    [
                        "MCP_TOOLS_MODE=off",
                        "MCP_SERVER_URL=http://dotenv.example/mcp",
                        "MCP_ALLOWED_TOOLS=from_dotenv",
                        "MCP_TIMEOUT_SECONDS=3",
                    ]
                ),
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "MCP_TOOLS_MODE": "server_metadata_only",
                    "MCP_SERVER_URL": "http://env.example/mcp",
                    "MCP_ALLOWED_TOOLS": "resolve_source_metadata",
                    "MCP_TIMEOUT_SECONDS": "9",
                },
                clear=True,
            ):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertEqual(config.mcp_tools_mode, "server_metadata_only")
            self.assertEqual(config.mcp_server_url, "http://env.example/mcp")
            self.assertEqual(config.mcp_allowed_tools, ["resolve_source_metadata"])
            self.assertEqual(config.mcp_timeout_seconds, 9)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertEqual(config.mcp_tools_mode, "off")
            self.assertIsNone(config.mcp_server_url)
            self.assertEqual(config.mcp_allowed_tools, ["resolve_source_metadata"])
            self.assertEqual(config.mcp_timeout_seconds, 5)

    def test_langsmith_environment_variables_override_dotenv_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "\n".join(
                    [
                        "LANGSMITH_TRACING=false",
                        "LANGSMITH_EVALUATION=false",
                        "LANGSMITH_API_KEY=from-dotenv",
                        "LANGSMITH_PROJECT=dotenv-project",
                        "LANGSMITH_DATASET_NAME=dotenv-dataset",
                        "LANGSMITH_ENDPOINT=https://dotenv.example/api",
                    ]
                ),
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "LANGSMITH_TRACING": "true",
                    "LANGSMITH_EVALUATION": "true",
                    "LANGSMITH_API_KEY": "from-env",
                    "LANGSMITH_PROJECT": "env-project",
                    "LANGSMITH_DATASET_NAME": "env-dataset",
                    "LANGSMITH_ENDPOINT": "https://env.example/api",
                },
                clear=True,
            ):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertTrue(config.langsmith_tracing)
            self.assertTrue(config.langsmith_evaluation)
            self.assertEqual(config.langsmith_api_key, "from-env")
            self.assertEqual(config.langsmith_project, "env-project")
            self.assertEqual(config.langsmith_dataset_name, "env-dataset")
            self.assertEqual(config.langsmith_endpoint, "https://env.example/api")

    def test_web_demo_safe_mode_can_be_read_from_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("WEB_DEMO_SAFE_MODE=false\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertFalse(config.web_demo_safe_mode)

    def test_external_service_settings_are_unset_without_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {}, clear=True):
                with patch("pathlib.Path.cwd", return_value=root):
                    config = StudioConfig.default()

            self.assertIsNone(config.milvus_uri)
            self.assertIsNone(config.embedding_model_name)
            self.assertIsNone(config.embedding_dimension)

    def test_env_example_does_not_contain_nonempty_api_keys(self):
        env_example = Path(".env.example").read_text(encoding="utf-8")

        for line in env_example.splitlines():
            if line.startswith(("DEEPSEEK_API_KEY=", "QWEN_API_KEY=", "DOUBAO_API_KEY=", "LANGSMITH_API_KEY=")):
                self.assertEqual(line.split("=", 1)[1], "")


if __name__ == "__main__":
    unittest.main()
