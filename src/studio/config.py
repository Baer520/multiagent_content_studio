from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ModelProviderConfig:
    base_url: str | None = None
    api_key: str | None = None


@dataclass(frozen=True)
class StudioConfig:
    root_dir: Path
    index_dir: Path
    default_top_k: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 160
    chunking_strategy: str = "recursive"
    vector_store_backend: str = "local"
    milvus_uri: str | None = None
    embedding_model_name: str | None = None
    embedding_dimension: int | None = None
    smoke_collection_name: str = "phase2_bge_smoke"
    model_provider: str = "local"
    deepseek_model_name: str | None = None
    qwen_model_name: str | None = None
    doubao_model_name: str | None = None
    model_max_retries: int = 2
    runs_dir: Path | None = None
    trace_mode: str = "off"
    langsmith_tracing: bool = False
    langsmith_evaluation: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "agentic-rag-content-studio"
    langsmith_dataset_name: str = "agentic-rag-content-studio-golden"
    langsmith_endpoint: str | None = None
    graph_mode: str = "mvp"
    max_retrieval_iterations: int = 2
    mcp_tools_mode: str = "off"
    mcp_server_url: str | None = None
    mcp_allowed_tools: list[str] | None = None
    mcp_timeout_seconds: int = 5
    critic_provider: str = "rules"
    critic_model_name: str = "deepseek-chat"
    critic_max_retries: int = 2
    reranker_provider: str = "none"
    reranker_model_name: str = "BAAI/bge-reranker-base"
    reranker_top_n: int | None = None
    reranker_candidate_multiplier: int = 3
    model_routing_mode: str = "global"
    model_routing_config: Path | None = None
    model_providers: dict[str, ModelProviderConfig] | None = None
    web_demo_safe_mode: bool = True

    @classmethod
    def default(cls, root_dir: str | Path | None = None) -> "StudioConfig":
        root = Path(root_dir) if root_dir is not None else Path.cwd()
        values = _load_dotenv(root / ".env") | os.environ
        return cls(
            root_dir=root,
            index_dir=root / "data" / "indexes",
            vector_store_backend=_get_config(values, "VECTOR_STORE_BACKEND", "local"),
            chunking_strategy=_get_config(values, "CHUNKING_STRATEGY", "recursive"),
            milvus_uri=_get_optional_config(values, "MILVUS_URI"),
            embedding_model_name=_get_optional_config(values, "EMBEDDING_MODEL_NAME"),
            embedding_dimension=_get_optional_int_config(values, "EMBEDDING_DIMENSION"),
            smoke_collection_name=_get_config(
                values,
                "SMOKE_COLLECTION_NAME",
                "phase2_bge_smoke",
            ),
            model_provider=_get_config(values, "MODEL_PROVIDER", "local"),
            deepseek_model_name=_get_optional_config(values, "DEEPSEEK_MODEL_NAME"),
            qwen_model_name=_get_config(values, "QWEN_MODEL_NAME", "qwen-plus"),
            doubao_model_name=_get_config(values, "DOUBAO_MODEL_NAME", "doubao-lite"),
            model_max_retries=int(_get_config(values, "MODEL_MAX_RETRIES", "2")),
            runs_dir=root / _get_config(values, "RUNS_DIR", "data/runs"),
            trace_mode=_get_config(values, "TRACE_MODE", "off"),
            langsmith_tracing=_get_bool_config(values, "LANGSMITH_TRACING", False),
            langsmith_evaluation=_get_bool_config(values, "LANGSMITH_EVALUATION", False),
            langsmith_api_key=_get_optional_config(values, "LANGSMITH_API_KEY"),
            langsmith_project=_get_config(values, "LANGSMITH_PROJECT", "agentic-rag-content-studio"),
            langsmith_dataset_name=_get_config(
                values,
                "LANGSMITH_DATASET_NAME",
                "agentic-rag-content-studio-golden",
            ),
            langsmith_endpoint=_get_optional_config(values, "LANGSMITH_ENDPOINT"),
            graph_mode=_get_config(values, "GRAPH_MODE", "mvp"),
            max_retrieval_iterations=int(_get_config(values, "MAX_RETRIEVAL_ITERATIONS", "2")),
            mcp_tools_mode=_get_config(values, "MCP_TOOLS_MODE", "off"),
            mcp_server_url=_get_optional_config(values, "MCP_SERVER_URL"),
            mcp_allowed_tools=_get_list_config(
                values,
                "MCP_ALLOWED_TOOLS",
                ["resolve_source_metadata"],
            ),
            mcp_timeout_seconds=int(_get_config(values, "MCP_TIMEOUT_SECONDS", "5")),
            critic_provider=_get_config(values, "CRITIC_PROVIDER", "rules"),
            critic_model_name=_get_config(
                values,
                "CRITIC_MODEL_NAME",
                _get_config(values, "DEEPSEEK_MODEL_NAME", "deepseek-chat"),
            ),
            critic_max_retries=int(_get_config(values, "CRITIC_MAX_RETRIES", "2")),
            reranker_provider=_get_config(values, "RERANKER_PROVIDER", "none"),
            reranker_model_name=_get_config(
                values,
                "RERANKER_MODEL_NAME",
                "BAAI/bge-reranker-base",
            ),
            reranker_top_n=_get_optional_int_config(values, "RERANKER_TOP_N"),
            reranker_candidate_multiplier=int(_get_config(values, "RERANKER_CANDIDATE_MULTIPLIER", "3")),
            model_routing_mode=_get_config(values, "MODEL_ROUTING_MODE", "global"),
            model_routing_config=root / _get_config(values, "MODEL_ROUTING_CONFIG", "config/models.yaml"),
            web_demo_safe_mode=_get_bool_config(values, "WEB_DEMO_SAFE_MODE", True),
            model_providers={
                "deepseek": ModelProviderConfig(
                    base_url=_get_optional_config(values, "DEEPSEEK_BASE_URL"),
                    api_key=_get_optional_config(values, "DEEPSEEK_API_KEY"),
                ),
                "qwen": ModelProviderConfig(
                    base_url=_get_optional_config(values, "QWEN_BASE_URL"),
                    api_key=_get_optional_config(values, "QWEN_API_KEY"),
                ),
                "doubao": ModelProviderConfig(
                    base_url=_get_optional_config(values, "DOUBAO_BASE_URL"),
                    api_key=_get_optional_config(values, "DOUBAO_API_KEY"),
                ),
            },
        )


def _load_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _get_config(values: os._Environ[str] | dict[str, str], key: str, default: str) -> str:
    value = values.get(key)
    return value if value not in (None, "") else default


def _get_optional_config(values: os._Environ[str] | dict[str, str], key: str) -> str | None:
    value = values.get(key)
    return value if value not in (None, "") else None


def _get_optional_int_config(values: os._Environ[str] | dict[str, str], key: str) -> int | None:
    value = _get_optional_config(values, key)
    return int(value) if value is not None else None


def _get_bool_config(values: os._Environ[str] | dict[str, str], key: str, default: bool) -> bool:
    value = values.get(key)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_list_config(
    values: os._Environ[str] | dict[str, str],
    key: str,
    default: list[str],
) -> list[str]:
    value = values.get(key)
    if value in (None, ""):
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]
