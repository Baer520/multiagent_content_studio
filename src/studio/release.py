from __future__ import annotations

from dataclasses import asdict, dataclass

from studio import __version__


@dataclass(frozen=True)
class ReleaseInfo:
    version: str
    release_name: str
    status: str
    default_modes: dict[str, str]
    demo_command: str
    verification_commands: list[str]
    docs: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_release_info() -> ReleaseInfo:
    return ReleaseInfo(
        version=__version__,
        release_name="Portfolio Web Demo",
        status="internal_alpha",
        default_modes={
            "model_provider": "local",
            "critic_provider": "rules",
            "graph_mode": "mvp",
            "mcp_tools_mode": "off",
        },
        demo_command=(
            ".venv\\Scripts\\python.exe -m studio.main demo --path examples/portfolio_docs "
            "--golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo "
            '--topic "Agentic RAG 内容工作流"'
        ),
        verification_commands=[
            ".venv\\Scripts\\ruff.exe check src tests",
            ".venv\\Scripts\\python.exe -m unittest discover -s tests",
            "$env:UV_CACHE_DIR='.uv-cache'; uv lock --check",
        ],
        docs=[
            "README.md",
            "CHANGELOG.md",
            "docs/portfolio_story.md",
            "docs/demo_script.md",
            "docs/deployment.md",
            "docs/demo_video_script.md",
            "docs/release_checklist.md",
            "docs/real_service_acceptance.md",
        ],
    )
