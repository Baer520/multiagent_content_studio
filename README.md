# MultiAgent Content Studio

基于 `PRD.md` 初始化的 LangChain / LangGraph / RAG 内容创作实战项目。

当前代码聚焦 **Phase 1 MVP 链路**：先跑通稳定、可测试、可追溯的 2-Step RAG，再逐步接入 Milvus、BAAI Embedding、国内大模型、LangGraph 条件路由和少量 MCP 工具调用。

## 当前能力

1. 使用 LangChain document loaders 加载本地 Markdown / TXT / PDF 文档。
2. 使用 LangChain `Document` 和 `RecursiveCharacterTextSplitter` 将文档切分为带 metadata 的 chunks。
3. 使用本地 JSON fallback 存储 chunks，接口边界对齐未来 Milvus adapter。
4. 根据主题检索相关 chunks。
5. 使用 deterministic local writer 生成带 citation 的文章草稿。
6. 校验 citation 的 `chunk_id` 和 `evidence_text`。
7. 运行最小 golden set，覆盖检索和引用回归。

## 快速开始

首次安装依赖：

```powershell
uv sync --extra dev
```

如果本机默认 `uv` 缓存目录受限，可以临时使用项目内缓存：

```powershell
$env:UV_CACHE_DIR='.uv-cache'
uv sync --extra dev
```

运行测试和 MVP 验证：

```powershell
$env:PYTHONPATH='src'

.venv\Scripts\python.exe -m unittest discover -s tests
.venv\Scripts\python.exe -m studio.main ingest --path examples/docs --collection langgraph_notes
.venv\Scripts\python.exe -m studio.main create --topic "LangGraph Agentic RAG" --collection langgraph_notes
.venv\Scripts\python.exe -c "from studio.studio import ContentStudio; from studio.evaluation.golden import run_golden_set; s=ContentStudio(); print(run_golden_set(s, 'examples/golden_set.yaml', 'langgraph_notes'))"
```

本地索引运行产物会写入 `data/indexes/`。该目录用于开发运行，不应提交生成的 JSON 索引文件。

## 项目结构

- `PRD.md`：产品需求、阶段规划和验收标准。
- `AGENT.md`：Agent 职责、状态模型、工具边界和开发规范。
- `docs/architecture.md`：LangChain / LangGraph 框架边界、Phase 1 临时实现和后续迁移方向。
- `config/models.yaml`：国内模型优先的路由策略配置草稿。
- `config/rag.yaml`：RAG 参数配置草稿。
- `examples/docs`：Phase 1 示例文档。
- `examples/golden_set.yaml`：最小 golden set 回归样例。
- `src/studio/ingestion`：基于 LangChain document loaders、`Document` 和 text splitter 的文档加载与切分。
- `src/studio/vectorstores`：向量库 adapter 边界，当前为本地 JSON fallback。
- `src/studio/retrieval`：query planning、retriever、grader 和 reranker 边界。
- `src/studio/agents`：writer、citation verifier、critic 等 Agent 边界。
- `src/studio/llms`：模型路由器和 deterministic fallback provider。
- `src/studio/graph`：Phase 1 MVP 编排流程。
- `src/studio/evaluation`：Phase 1 golden set 评估工具。
- `tests`：切分、引用校验、golden set 和 MVP 工作流测试。

## Phase 1 验收口径

- `ingest` 能成功索引 `examples/docs`。
- `create` 能生成带 citation 的文章。
- 每个 citation 的 `chunk_id` 必须存在于本次 retrieved chunks。
- 每个 citation 的 `evidence_text` 必须是对应 chunk 原文子串。
- `examples/golden_set.yaml` 的 3 个样例必须全部通过。
- `.venv\Scripts\python.exe -m unittest discover -s tests` 必须通过。

## 下一步实现方向

1. 接入真实 Milvus adapter。
2. 接入 BAAI embedding。
3. 在 `ModelRouter` 后接入 DeepSeek / Qwen / 豆包 Provider。
4. 增加 LangSmith `metadata_only` trace。
5. 使用 LangGraph `StateGraph` 实现 Agentic RAG 条件路由。
6. 在 Phase 4 接入 1-2 个受控 MCP 工具。
