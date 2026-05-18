from __future__ import annotations

from dataclasses import asdict, dataclass

from studio.config import StudioConfig


@dataclass(frozen=True)
class DoctorFinding:
    code: str
    severity: str
    message: str


@dataclass(frozen=True)
class DoctorReport:
    status: str
    summary: str
    checks: list[str]
    findings: list[DoctorFinding]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_doctor_report(config: StudioConfig) -> DoctorReport:
    checks = [
        "paths",
        "vector_store",
        "writer_provider",
        "critic_provider",
        "langsmith",
        "mcp",
    ]
    findings: list[DoctorFinding] = []

    _check_paths(config, findings)
    _check_vector_store(config, findings)
    _check_writer_provider(config, findings)
    _check_critic_provider(config, findings)
    _check_langsmith(config, findings)
    _check_mcp(config, findings)

    status = "error" if any(finding.severity == "error" for finding in findings) else "ok"
    summary = (
        "Configuration is ready for local deterministic runs."
        if status == "ok"
        else "Configuration needs attention before running enabled external services."
    )
    return DoctorReport(status=status, summary=summary, checks=checks, findings=findings)


def _check_paths(config: StudioConfig, findings: list[DoctorFinding]) -> None:
    if not config.root_dir.exists():
        findings.append(
            DoctorFinding(
                code="missing_root_dir",
                severity="error",
                message="Project root directory does not exist.",
            )
        )


def _check_vector_store(config: StudioConfig, findings: list[DoctorFinding]) -> None:
    if config.vector_store_backend not in {"local", "milvus"}:
        findings.append(
            DoctorFinding(
                code="unsupported_vector_store_backend",
                severity="error",
                message="VECTOR_STORE_BACKEND must be local or milvus.",
            )
        )
        return
    if config.vector_store_backend != "milvus":
        return
    if not config.milvus_uri:
        findings.append(
            DoctorFinding(
                code="missing_milvus_uri",
                severity="error",
                message="VECTOR_STORE_BACKEND=milvus requires MILVUS_URI.",
            )
        )
    if not config.embedding_model_name:
        findings.append(
            DoctorFinding(
                code="missing_embedding_model",
                severity="error",
                message="VECTOR_STORE_BACKEND=milvus requires EMBEDDING_MODEL_NAME.",
            )
        )
    if not config.embedding_dimension:
        findings.append(
            DoctorFinding(
                code="missing_embedding_dimension",
                severity="error",
                message="VECTOR_STORE_BACKEND=milvus requires EMBEDDING_DIMENSION.",
            )
        )


def _check_writer_provider(config: StudioConfig, findings: list[DoctorFinding]) -> None:
    if config.model_provider == "local":
        return
    if config.model_provider not in {"deepseek", "qwen", "doubao"}:
        findings.append(
            DoctorFinding(
                code="unsupported_model_provider",
                severity="error",
                message="MODEL_PROVIDER must be local, deepseek, qwen, or doubao.",
            )
        )
        return
    provider = (config.model_providers or {}).get(config.model_provider)
    if not provider or not provider.api_key:
        findings.append(
            DoctorFinding(
                code="missing_model_api_key",
                severity="error",
                message=f"MODEL_PROVIDER={config.model_provider} requires its API key.",
            )
        )
    if not provider or not provider.base_url:
        findings.append(
            DoctorFinding(
                code="missing_model_base_url",
                severity="error",
                message=f"MODEL_PROVIDER={config.model_provider} requires its base URL.",
            )
        )


def _check_critic_provider(config: StudioConfig, findings: list[DoctorFinding]) -> None:
    if config.critic_provider == "rules":
        return
    if config.critic_provider != "deepseek":
        findings.append(
            DoctorFinding(
                code="unsupported_critic_provider",
                severity="error",
                message="CRITIC_PROVIDER must be rules or deepseek.",
            )
        )
        return
    provider = (config.model_providers or {}).get("deepseek")
    if not provider or not provider.api_key:
        findings.append(
            DoctorFinding(
                code="missing_critic_api_key",
                severity="error",
                message="CRITIC_PROVIDER=deepseek requires DEEPSEEK_API_KEY.",
            )
        )


def _check_langsmith(config: StudioConfig, findings: list[DoctorFinding]) -> None:
    if not (config.langsmith_tracing or config.langsmith_evaluation):
        return
    if config.trace_mode != "metadata_only":
        findings.append(
            DoctorFinding(
                code="langsmith_requires_metadata_trace",
                severity="error",
                message="LangSmith tracing/evaluation requires TRACE_MODE=metadata_only.",
            )
        )
    if not config.langsmith_api_key:
        findings.append(
            DoctorFinding(
                code="missing_langsmith_api_key",
                severity="error",
                message="LangSmith tracing/evaluation requires LANGSMITH_API_KEY.",
            )
        )


def _check_mcp(config: StudioConfig, findings: list[DoctorFinding]) -> None:
    if config.mcp_tools_mode not in {"off", "metadata_only", "server_metadata_only"}:
        findings.append(
            DoctorFinding(
                code="unsupported_mcp_tools_mode",
                severity="error",
                message="MCP_TOOLS_MODE must be off, metadata_only, or server_metadata_only.",
            )
        )
        return
    if config.mcp_tools_mode == "server_metadata_only" and not config.mcp_server_url:
        findings.append(
            DoctorFinding(
                code="missing_mcp_server_url",
                severity="error",
                message="MCP_TOOLS_MODE=server_metadata_only requires MCP_SERVER_URL.",
            )
        )
