from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class NodeModelConfig:
    node: str
    primary_model: str
    fallback_model: str | None = None
    temperature: float | None = None
    provider: str = "local"


@dataclass(frozen=True)
class ModelRoutingPolicy:
    provider_priority: list[str] = field(default_factory=lambda: ["local"])
    max_budget_usd: float = 0.0
    nodes: dict[str, NodeModelConfig] = field(default_factory=dict)

    def node(self, name: str) -> NodeModelConfig | None:
        return self.nodes.get(name)


def load_model_routing_policy(path: str | Path) -> ModelRoutingPolicy:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Model routing config does not exist: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    defaults = dict(payload.get("defaults") or {})
    nodes = {
        str(name): _node_config(str(name), dict(value or {}))
        for name, value in dict(payload.get("nodes") or {}).items()
    }
    return ModelRoutingPolicy(
        provider_priority=[str(item) for item in defaults.get("provider_priority", ["local"])],
        max_budget_usd=float(defaults.get("max_budget_usd", 0.0)),
        nodes=nodes,
    )


def infer_provider_from_model(model_name: str | None) -> str:
    if not model_name:
        return "local"
    normalized = model_name.lower()
    if normalized in {"rules", "deterministic-rules"}:
        return "rules"
    if normalized.startswith("deepseek"):
        return "deepseek"
    if normalized.startswith("qwen"):
        return "qwen"
    if normalized.startswith("doubao"):
        return "doubao"
    return "local"


def _node_config(node: str, value: dict[str, Any]) -> NodeModelConfig:
    primary_model = str(value.get("primary_model", "deterministic-fallback"))
    return NodeModelConfig(
        node=node,
        primary_model=primary_model,
        fallback_model=value.get("fallback_model"),
        temperature=float(value["temperature"]) if value.get("temperature") is not None else None,
        provider=infer_provider_from_model(primary_model),
    )
