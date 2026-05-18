# Release Checklist

Use this checklist when preparing an internal release or demo handoff.

## 1. Branch And Version

- Confirm feature work is merged to `main`.
- Confirm `pyproject.toml` and `src/studio/__init__.py` expose the same version.
- Run `studio release-info` and confirm the reported docs and verification commands are current.

## 2. Automated Verification

```powershell
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\python.exe -m unittest discover -s tests
$env:UV_CACHE_DIR='.uv-cache'; uv lock --check
```

All three commands must pass before tagging or handing off.

## 3. Local Demo Verification

```powershell
.venv\Scripts\python.exe -m studio.main demo --path examples/docs --golden-set examples/golden_set.yaml --collection demo_notes --topic "LangGraph Agentic RAG"
```

Confirm the JSON output includes:

- `task_id`
- `status.status = succeeded`
- `exports.markdown = available`
- `exports.json = available`
- `evaluation.total_cases`

## 4. Real-service Verification

Follow `docs/real_service_acceptance.md` for optional checks:

- Milvus + BGE smoke
- Real collection ingest/create/status/export/evaluate
- Optional DeepSeek/Qwen/Doubao writer provider
- Optional LangSmith metadata-only evaluation
- Optional agentic MCP metadata tools

## 5. Handoff Notes

- Keep `.env` local and do not commit API keys.
- Treat `data/indexes/` and `data/runs/` as runtime artifacts.
- If tagging, use the package version from `studio release-info`.
- If pushing, push `main` and the tag together after verification.
