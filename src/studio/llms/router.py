from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from studio.config import StudioConfig
from studio.llms.providers import DeepSeekDraftProvider, LocalDraftProvider
from studio.models.schemas import Citation, ModelCallSummary, RetrievedChunk


class ModelRouter(Runnable[dict[str, Any], tuple[str, list[Citation]]]):
    """Domestic-model-first router boundary with a deterministic local fallback."""

    def __init__(self, config: StudioConfig | None = None) -> None:
        self.config = config or StudioConfig.default()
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
        return self.local_provider
