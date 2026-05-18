# Changelog

## 0.2.0 - Phase 5 Demo Readiness

This release promotes the project from staged RAG feature work to an internal-alpha demo baseline.

### Added

- Configuration `doctor` command for release and real-service readiness checks.
- Local deterministic `demo` command for end-to-end validation: ingest, create, status, export, and evaluate.
- `release-info` command that reports release version, default safe modes, verification commands, and release documentation.
- Real-service acceptance guide for local demo, Milvus/BGE smoke, LangSmith evaluation, optional model providers, and MCP metadata tools.
- Release checklist for repeatable merge, verification, tagging, and handoff.

### Changed

- Package version bumped to `0.2.0`.
- README now documents Phase 5 demo readiness and release-stage entrypoints.

### Verification

- `.venv\Scripts\ruff.exe check src tests`
- `.venv\Scripts\python.exe -m unittest discover -s tests`
- `$env:UV_CACHE_DIR='.uv-cache'; uv lock --check`
