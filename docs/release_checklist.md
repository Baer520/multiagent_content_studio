# 发布检查清单

准备内部发布或 demo 交付时，按这份清单核对。

## 1. 分支与版本

- 确认功能分支已经合并到 `main`。
- 确认 `pyproject.toml` 和 `src/studio/__init__.py` 中的版本号一致。
- 运行 `studio release-info`，确认输出的文档入口和验证命令是最新的。

## 2. 自动化验证

```powershell
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\python.exe -m unittest discover -s tests
$env:UV_CACHE_DIR='.uv-cache'; uv lock --check
```

打 tag 或交付前，上面三条命令必须全部通过。

## 3. 配置诊断

```powershell
.venv\Scripts\python.exe -m studio.main doctor
```

确认 JSON 输出：

- 本地默认配置应返回 `status = ok`。
- 启用 Milvus、真实模型、LangSmith 或 MCP server 时，如果缺少关键配置，应先修复 `findings` 中的 error。
- 输出中不应包含 API key、prompt、chunk 原文或完整文章正文。

## 4. 本地 Demo 验证

```powershell
.venv\Scripts\python.exe -m studio.main demo --path examples/docs --golden-set examples/golden_set.yaml --collection demo_notes --topic "LangGraph Agentic RAG"
```

确认 JSON 输出至少包含：

- `task_id`
- `status.status = succeeded`
- `exports.markdown = available`
- `exports.json = available`
- `evaluation.total_cases`

## 5. 真实服务验证

可按 `docs/real_service_acceptance.md` 执行可选的真实服务检查：

- Milvus + BGE smoke test
- 真实 collection 的 ingest/create/status/export/evaluate 链路
- 可选 DeepSeek/Qwen/Doubao writer provider
- 可选 LangSmith metadata-only evaluation
- 可选 agentic MCP metadata tools

## 6. 交付注意事项

- `.env` 只保留在本地，不提交 API key。
- `data/indexes/` 和 `data/runs/` 是运行产物，不作为源码提交。
- 如需打 tag，使用 `studio release-info` 输出的 package version。
- 如需推送，完成验证后一起推送 `main` 和对应 tag。
