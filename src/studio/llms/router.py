from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from studio.config import StudioConfig
from studio.llms.providers import DeepSeekDraftProvider, LocalDraftProvider, OpenAICompatibleDraftProvider
from studio.models.schemas import Citation, ModelCallSummary, RetrievedChunk
from studio.routing import infer_provider_from_model, load_model_routing_policy


class ModelRouter(Runnable[dict[str, Any], tuple[str, list[Citation]]]):
    """Domestic-model-first router boundary with a deterministic local fallback."""

    def __init__(self, config: StudioConfig | None = None, node_name: str = "grounded_writer") -> None:
        self.config = config or StudioConfig.default()
        self.node_name = node_name
        self.local_provider = LocalDraftProvider()
        self.provider = self._build_provider()
        self.last_call = ModelCallSummary(provider="local", model="deterministic-fallback")

    def invoke(
        self,
        input: dict[str, Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> tuple[str, list[Citation]]:
        result = self.provider.invoke(input, config=config, **kwargs)
        self.last_call = getattr(self.provider, "last_call", self.last_call)
        return result

    def generate_article(self, topic: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        return self.invoke({"topic": topic, "chunks": chunks})

    def _build_provider(self) -> Runnable[dict[str, Any], tuple[str, list[Citation]]]:
        if self.config.model_routing_mode.lower() == "node":
            policy = load_model_routing_policy(self.config.model_routing_config or "config/models.yaml")
            node = policy.node(self.node_name)
            if node is None:
                return self.local_provider
            provider_name = node.provider or infer_provider_from_model(node.primary_model)
            if provider_name == "deepseek":
                provider_config = (self.config.model_providers or {}).get("deepseek")
                if provider_config is None or not provider_config.api_key:
                    return self.local_provider
                return DeepSeekDraftProvider(
                    model_name=node.primary_model,
                    base_url=provider_config.base_url,
                    api_key=provider_config.api_key,
                    max_retries=self.config.model_max_retries,
                )
            if provider_name in {"qwen", "doubao"}:
                return self._build_openai_compatible_provider(provider_name, model_name=node.primary_model)
            return self.local_provider
        if self.config.model_provider == "deepseek":
            provider_config = (self.config.model_providers or {}).get("deepseek")
            if provider_config is None or not provider_config.api_key:
                raise ValueError("DEEPSEEK_API_KEY must be set when MODEL_PROVIDER=deepseek")
            if not self.config.deepseek_model_name:
                raise ValueError("DEEPSEEK_MODEL_NAME must be set when MODEL_PROVIDER=deepseek")
            return DeepSeekDraftProvider(
                model_name=self.config.deepseek_model_name,
                base_url=provider_config.base_url,
                api_key=provider_config.api_key,
                max_retries=self.config.model_max_retries,
            )
        if self.config.model_provider in {"qwen", "doubao"}:
            return self._build_openai_compatible_provider(self.config.model_provider)
        return self.local_provider

    def _build_openai_compatible_provider(
        self,
        provider_name: str,
        model_name: str | None = None,
    ) -> OpenAICompatibleDraftProvider:
        provider_config = (self.config.model_providers or {}).get(provider_name)
        api_key_name = f"{provider_name.upper()}_API_KEY"
        model_key_name = f"{provider_name.upper()}_MODEL_NAME"
        model_name = model_name or getattr(self.config, f"{provider_name}_model_name", None)
        if provider_config is None or not provider_config.api_key:
            raise ValueError(f"{api_key_name} must be set when MODEL_PROVIDER={provider_name}")
        if not model_name:
            raise ValueError(f"{model_key_name} must be set when MODEL_PROVIDER={provider_name}")
        return OpenAICompatibleDraftProvider(
            provider_name=provider_name,
            model_name=model_name,
            base_url=provider_config.base_url,
            api_key=provider_config.api_key,
            max_retries=self.config.model_max_retries,
        )
