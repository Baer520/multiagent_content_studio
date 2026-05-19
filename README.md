# MultiAgent Content Studio

基于 `PRD.md` 初始化的 LangChain / LangGraph / RAG 内容创作实战项目。

当前代码已完成 **Phase 1 MVP 链路**，并推进到 **Phase 2A/2B/2C/3A/3B/3C/3D/4A/4B/4C/4D/4E/4F/4G/4H/4I/5**：本地 JSON fallback 与真实 Milvus + BGE embedding 可以通过 `.env` 切换，生成侧默认保持 deterministic，可通过配置 opt-in 接入 DeepSeek/Qwen/豆包 writer，并支持本地任务持久化、`status` / `export`、metadata-only trace、PDF 解析质量报告、rules-only 质量评估闭环、opt-in BGE reranker、opt-in semantic chunking A/B 评估、RAG evaluation report、opt-in LangGraph 条件检索循环、optional LLM Judge critic、metadata-only MCP 工具调用记录、可配置 LangSmith trace / evaluation 发送、显式 collection 管理、节点级模型路由 metadata、MCP 工具权限白名单和本地一键 demo 验收。

## 作品集展示入口

这是一个面向个人作品集展示的 Agentic RAG 工程项目。它展示的重点不是“调一次大模型生成文章”，而是完整 AI 应用链路：文档接入、PDF metadata、向量检索、citation 校验、质量评分、golden set evaluation、metadata-only trace、provider fallback、配置诊断和 Web 演示。

推荐面试/答辩演示顺序：

```powershell
.venv\Scripts\python.exe -m studio.main release-info
.venv\Scripts\python.exe -m studio.main doctor
.venv\Scripts\python.exe -m studio.main demo --path examples/portfolio_docs --golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo --topic "Agentic RAG 内容工作流"
.venv\Scripts\python.exe -m studio.main evaluate --golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo
.venv\Scripts\python.exe -m studio.web.main
```

Web Demo 启动后访问 `http://127.0.0.1:8000`。页面默认走 local deterministic 路径，不需要 API key，也不依赖真实 Milvus；真实 Milvus、DeepSeek/Qwen/豆包、LangSmith 和 MCP server 都保留为 `.env` opt-in 高级演示。项目讲解稿见 `docs/portfolio_story.md`，5-8 分钟演示脚本见 `docs/demo_script.md`。

如果 8000 端口已被占用，可以直接使用已有页面，或改用 `.venv\Scripts\python.exe -m studio.web.main --port 8001` 启动第二个实例。

Web Demo 默认启用 `WEB_DEMO_SAFE_MODE=true`，会强制使用 local writer、rules critic 和 local vector store。若要让页面读取 `.env` 中的 `MODEL_PROVIDER=deepseek|qwen|doubao`，设置 `WEB_DEMO_SAFE_MODE=false` 并重启 Web 服务。

Web 页面支持上传 `.md`、`.txt`、`.pdf`，上传后会自动更新 `Docs Path`。可以用 `Queue Ingest` 展示任务队列，再继续点击 `Create`、`Export` 和 `Evaluate` 演示完整 RAG 工作流。部署说明见 `docs/deployment.md`，演示视频脚本见 `docs/demo_video_script.md`。

## 当前能力

1. 使用 LangChain document loaders 加载本地 Markdown / TXT / PDF 文档。
2. 使用 LangChain `Document` 和 `RecursiveCharacterTextSplitter` 将文档切分为带 metadata 的 chunks。
3. 支持 `VECTOR_STORE_BACKEND=local` 的本地 JSON fallback，保留稳定的 Phase 1 离线验证路径。
4. 支持 `VECTOR_STORE_BACKEND=milvus` 的真实 Milvus 后端，使用 BGE embedding 写入和检索 chunks。
5. 使用 deterministic local writer 生成带 citation 的文章草稿。
6. 校验 citation 的 `chunk_id` 和 `evidence_text`。
7. 运行最小 golden set，覆盖检索和引用回归。
8. 使用 `collections` 查看知识库名称、chunk 数、后端类型、索引路径或 Milvus URI、向量字段、主键字段、metric、index 参数和 metadata 字段。
9. 使用 `smoke-milvus` 对 `.env` 中的 Milvus URI 与 BGE embedding 做端到端 smoke test。
10. 使用 retrieval parity 工具对比 reference store 与 candidate store 的检索命中情况。
11. 使用 `MODEL_PROVIDER=deepseek` opt-in 接入 DeepSeek OpenAI-compatible endpoint，失败时按配置重试并降级到 deterministic writer。
12. 使用本地 JSON run store 保存 `create` 结果，并通过 `status` / `export` 查看任务状态、文章、引用、检索 metadata 和模型调用摘要。
13. `ingest` 会为 PDF 返回解析报告，记录页数、空白页、失败文件和 PDF chunk 的 page/section metadata。
14. `create` 会输出 citation report、context grade 和 quality report，`status` / `export` 可查看质量摘要和评估结论。
15. 设置 `RERANKER_PROVIDER=bge` 后，`create` 会在检索候选 chunks 后执行 BGE rerank，并保存 metadata-only rerank summary。
16. 设置 `CHUNKING_STRATEGY=semantic` 后，`ingest` 会使用 deterministic semantic chunking，并可通过 Python API 对比 recursive 与 semantic 两种切分策略。
17. 使用 `evaluate` 和 `evaluate-chunking` 输出标准 JSON 评估报告，聚合 golden set、质量评分、rerank 状态和 chunking A/B 结果。
18. 设置 `GRAPH_MODE=agentic` 后，`create` 会使用 LangGraph `StateGraph` 执行 rules-only 条件检索循环，支持补充查询、最大迭代停止和 agentic loop summary。
19. 设置 `CRITIC_PROVIDER=deepseek` 后，质量评估会 opt-in 调用 DeepSeek Judge；默认 `CRITIC_PROVIDER=rules` 仍保持 deterministic rules-only 路径。
20. 设置 `MODEL_PROVIDER=qwen|doubao` 后，writer 会通过 OpenAI-compatible endpoint 调用对应真实模型，失败时降级 deterministic writer。
21. 设置 `GRAPH_MODE=agentic` 且 `MCP_TOOLS_MODE=metadata_only` 后，citation source metadata resolver 会记录工具调用摘要，并写入 status、JSON export 和 trace。
22. 设置 `LANGSMITH_TRACING=true` 且配置 `LANGSMITH_API_KEY` 后，metadata-only trace 会发送到 LangSmith；失败或缺 key 不影响 `create`。
23. 使用 `drop-collection` / `reset-collection` 显式清理 local JSON 或 Milvus collection；删除类命令必须传 `--yes`。
24. 设置 `MODEL_ROUTING_MODE=node` 后，`create` 会读取 `config/models.yaml` 的节点级模型策略，并在结果中记录 routing/budget summary。
25. 设置 `MCP_TOOLS_MODE=server_metadata_only` 后，可通过 `MCP_SERVER_URL` 调用真实 MCP server adapter，并用 `MCP_ALLOWED_TOOLS` 做白名单控制。
26. 设置 `LANGSMITH_EVALUATION=true` 且配置 `LANGSMITH_API_KEY` 后，`evaluate` 会把 metadata-only case 结果发送到 LangSmith dataset。
27. 使用 `demo` 命令运行本地 deterministic 端到端验收：ingest、create、status、export 和 evaluation 会汇总为一个 JSON demo report。
28. 使用 `doctor` 命令做配置诊断，提前发现 Milvus、真实模型、LangSmith 或 MCP server 已启用但缺少关键配置的问题。
29. 使用 `python -m studio.web.main` 启动 FastAPI Web Demo，通过浏览器体验 release-info、doctor 和 `/api/demo`。

## 快速开始

首次安装依赖：

```powershell
uv sync --extra dev
uv sync --extra web
```

如果本机默认 `uv` 缓存目录受限，可以临时使用项目内缓存：

```powershell
$env:UV_CACHE_DIR='.uv-cache'
uv sync --extra dev
```

复制 `.env.example` 为 `.env`，把本机 Milvus、embedding 模型和后续模型 Provider 配置放在 `.env` 中：

```dotenv
VECTOR_STORE_BACKEND=milvus
MILVUS_URI=http://localhost:19530
EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5
EMBEDDING_DIMENSION=512
SMOKE_COLLECTION_NAME=phase2_bge_smoke

DEEPSEEK_BASE_URL=
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL_NAME=deepseek-chat
QWEN_BASE_URL=
QWEN_API_KEY=
QWEN_MODEL_NAME=qwen-plus
DOUBAO_BASE_URL=
DOUBAO_API_KEY=
DOUBAO_MODEL_NAME=doubao-lite
LANGSMITH_API_KEY=
LANGSMITH_TRACING=false
LANGSMITH_EVALUATION=false
LANGSMITH_PROJECT=multiagent-content-studio
LANGSMITH_DATASET_NAME=multiagent-content-studio-golden
LANGSMITH_ENDPOINT=

MODEL_PROVIDER=local
MODEL_MAX_RETRIES=2
MODEL_ROUTING_MODE=global
MODEL_ROUTING_CONFIG=config/models.yaml
RUNS_DIR=data/runs
TRACE_MODE=metadata_only
GRAPH_MODE=mvp
MAX_RETRIEVAL_ITERATIONS=2
MCP_TOOLS_MODE=off
MCP_SERVER_URL=
MCP_ALLOWED_TOOLS=resolve_source_metadata
MCP_TIMEOUT_SECONDS=5
CRITIC_PROVIDER=rules
CRITIC_MODEL_NAME=deepseek-chat
CRITIC_MAX_RETRIES=2
CHUNKING_STRATEGY=recursive
RERANKER_PROVIDER=none
RERANKER_MODEL_NAME=BAAI/bge-reranker-base
RERANKER_TOP_N=5
RERANKER_CANDIDATE_MULTIPLIER=3
```

运行测试和基础验证：

```powershell
$env:PYTHONPATH='src'

.venv\Scripts\python.exe -m unittest discover -s tests
.venv\Scripts\python.exe -m studio.main release-info
.venv\Scripts\python.exe -m studio.main doctor
.venv\Scripts\python.exe -m studio.main demo --path examples/docs --golden-set examples/golden_set.yaml --collection demo_notes --topic "LangGraph Agentic RAG"
.venv\Scripts\python.exe -m studio.web.main
.venv\Scripts\python.exe -m studio.main ingest --path examples/docs --collection langgraph_notes
.venv\Scripts\python.exe -m studio.main collections
.venv\Scripts\python.exe -m studio.main smoke-milvus
.venv\Scripts\python.exe -m studio.main create --topic "LangGraph Agentic RAG" --collection langgraph_notes
.venv\Scripts\python.exe -m studio.main status --task-id <task_id>
.venv\Scripts\python.exe -m studio.main export --task-id <task_id> --format markdown
.venv\Scripts\python.exe -m studio.main export --task-id <task_id> --format json
.venv\Scripts\python.exe -m studio.main evaluate --golden-set examples/golden_set.yaml --collection langgraph_notes
.venv\Scripts\python.exe -m studio.main evaluate-chunking --path examples/docs --golden-set examples/golden_set.yaml --collection-prefix langgraph_ab
.venv\Scripts\python.exe -c "from studio.studio import ContentStudio; from studio.evaluation.golden import run_golden_set; s=ContentStudio(); print(run_golden_set(s, 'examples/golden_set.yaml', 'langgraph_notes'))"
.venv\Scripts\python.exe -m studio.main drop-collection --collection langgraph_notes --yes
```

如果使用 `VECTOR_STORE_BACKEND=local`，本地索引运行产物会写入 `data/indexes/`。该目录用于开发运行，不应提交生成的 JSON 索引文件。

`demo` 命令会强制走本地 JSON backend、deterministic writer、rules critic 和 MVP graph，用于快速确认主链路可用。输出包含 collection、topic、task_id、ingest 摘要、status 摘要、Markdown/JSON export 可用性和 evaluation 摘要；不包含 retrieved chunk 原文、prompt、API key 或完整文章正文。真实 Milvus、BGE reranker、LangSmith evaluation 和 MCP server 的手动验收步骤见 `docs/real_service_acceptance.md`。

`release-info` 命令会返回当前版本、内部发布状态、默认安全模式、核心验证命令和发布文档入口，用于合并发布前后的快速核对。

`doctor` 命令会读取 `.env` / 环境变量并输出 JSON 配置诊断报告。默认本地 deterministic 配置应返回 `status="ok"`；如果启用了 Milvus、真实 writer/Judge、LangSmith 或 server-backed MCP 但缺少 URI、API key、embedding 维度等关键配置，会返回 `status="error"` 和对应 finding code。诊断报告不输出 API key、完整 prompt 或 chunk 原文。

如果使用 `VECTOR_STORE_BACKEND=milvus`，`ingest` 会将 chunks 和 embeddings 写入 `.env` 中的 `MILVUS_URI`；`create` 会从 Milvus 检索 chunks 并继续走当前 deterministic writer 与 citation verifier。

`collections` 会返回当前知识库名称、chunk 数、后端类型、索引路径、向量字段、主键字段、metric、index 类型/参数和 metadata 字段；Milvus 后端会从 collection 中抽样推断 metadata 字段，避免只依赖进程内缓存。

`drop-collection --collection <name> --yes` 会显式删除对应 local JSON 索引文件或 Milvus collection，并返回 operation report，包括删除前 chunk 数、后端类型和错误摘要。`reset-collection --collection <name> --yes` 使用同一条安全路径清空 collection，后续可重新运行 `ingest` 创建。未传 `--yes` 时命令会拒绝执行，避免误删。

非 Windows 环境可使用 Milvus Lite `.db` URI；Windows 开发环境建议使用 Docker/独立 Milvus 服务 URI，因为 `milvus-lite` 依赖当前不安装到 `win32` 平台。

如果 Milvus 服务运行在 `.env` 的 `MILVUS_URI`，可以用 `smoke-milvus` 运行端到端验证。该命令读取 `.env` 中的 `EMBEDDING_MODEL_NAME`、`EMBEDDING_DIMENSION` 和 `SMOKE_COLLECTION_NAME`，写入两个测试 chunk，检索确认 `smoke_milvus` 是 top hit，然后默认清理测试 collection。需要临时覆盖配置时可传 `--milvus-uri`、`--collection`、`--model-name` 或 `--dimension`；需要保留 collection 时加 `--keep-collection`。

`MODEL_PROVIDER=local` 会继续使用 deterministic writer；`MODEL_PROVIDER=deepseek` 会通过 LangChain `ChatOpenAI` 接入 `DEEPSEEK_BASE_URL` / `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL_NAME`。DeepSeek 结构化输出解析失败会按 `MODEL_MAX_RETRIES` 重试，仍失败则降级到 deterministic writer，并在任务结果中记录 fallback reason。

`MODEL_PROVIDER=qwen` 和 `MODEL_PROVIDER=doubao` 使用同一 OpenAI-compatible writer provider 边界，分别读取 `QWEN_BASE_URL` / `QWEN_API_KEY` / `QWEN_MODEL_NAME` 和 `DOUBAO_BASE_URL` / `DOUBAO_API_KEY` / `DOUBAO_MODEL_NAME`。真实模型必须显式 opt-in；生成结果仍要求结构化 `article + citations`，citation 的 `evidence_text` 必须来自 retrieved chunk 原文，失败时按 `MODEL_MAX_RETRIES` 重试并降级 deterministic writer。

`create` 会返回 `task_id` 和 `status`，并把结果保存到 `RUNS_DIR`。`status` 返回任务状态、collection、provider/model 和 fallback 信息；`export` 支持 Markdown 与 JSON。JSON export 会保留引用、检索片段 metadata、模型调用摘要和 trace metadata，但不会导出 API key 或 retrieved chunk 原文。

PDF 会在 `ingest` 返回 JSON 中增加 `pdf_reports`。每个报告包含 `source`、`pages_total`、`pages_loaded`、`pages_failed`、`empty_pages`、`status` 和 `error_summary`。空白页不会进入索引；损坏 PDF 会记录到 `failed_documents` 和 `pdf_reports`，同目录下其他 Markdown/TXT/PDF 文件会继续处理。PDF chunks 会保留 `source`、`title`、`file_type=".pdf"`、`page`，并推断 `section`：优先使用页面首个短非空行，其次文件标题，最后 `page_<page>`。

Phase 3A 的质量评估是 deterministic rules-only，不调用 LLM Judge。`create` 会生成 `citation_report`、`context_grade` 和 `quality_report`；Markdown export 会增加 `## Quality` 小节，JSON export 会包含完整质量报告。`status` 会返回 `quality` 摘要，包括 overall、citation accuracy、context coverage、rewrite_required 和 next_action。

Phase 3B 的 reranker 默认关闭。设置 `RERANKER_PROVIDER=bge` 后，检索会先按 `RERANKER_CANDIDATE_MULTIPLIER` 扩大候选数，再用 `RERANKER_MODEL_NAME` 指定的 BGE CrossEncoder 重排，并返回 `RERANKER_TOP_N` 条。reranker 失败时会降级到原 score 排序，并在 `rerank_summary` 中记录 fallback；summary 不记录 query、chunk 原文或密钥。

Phase 3C 的 semantic chunking 默认关闭。`CHUNKING_STRATEGY=recursive` 保持既有 `RecursiveCharacterTextSplitter` 行为；`CHUNKING_STRATEGY=semantic` 会按段落主题漂移进行 deterministic semantic grouping，再保留 `section`、`chunk_id`、PDF page 等 metadata，并额外写入 `chunking_strategy`。A/B 评估可通过 `studio.evaluation.compare_chunking_strategies(...)` 在本地 JSON store 中分别索引 recursive/semantic collection，并返回每种策略的 chunk 数、golden set 结果和 winner。

Phase 3D 将评估结果标准化为 JSON report。`evaluate` 会基于已有 collection 和 golden set 输出 `total_cases`、`passed_cases`、`average_coverage`、`average_citation_accuracy`、failures、recommendations 和 per-case 结果；`evaluate-chunking` 会分别索引 recursive/semantic collection 并输出 A/B 对比。报告不导出 API key、prompt 或 retrieved chunk 原文。

Phase 4A 的 LangGraph Agentic RAG 默认关闭。`GRAPH_MODE=mvp` 保持既有串行流程；`GRAPH_MODE=agentic` 会使用 LangGraph `StateGraph` 串联 `plan_queries -> retrieve -> grade_context -> write -> verify_and_score`。当检索上下文不足且未达到 `MAX_RETRIEVAL_ITERATIONS` 时，会生成补充查询并再次检索；达到上限后以 `stop_reason="max_iterations"` 输出。`status` / JSON export 会包含 `agentic_loop_summary`，metadata-only trace 只记录 plan/retrieve/grade/write 的 metadata，不记录 chunk 原文或 API key。

Phase 4B 的 LLM Judge Critic 默认关闭。`CRITIC_PROVIDER=rules` 会继续使用 deterministic rules-only quality report；`CRITIC_PROVIDER=deepseek` 会通过 LangChain `ChatOpenAI` 调用 `DEEPSEEK_BASE_URL` / `DEEPSEEK_API_KEY` / `CRITIC_MODEL_NAME`，要求 Judge 返回结构化 JSON 评分。调用或解析失败会按 `CRITIC_MAX_RETRIES` 重试，仍失败则降级到 rules-only，并在 `judge_summary` 中记录 fallback。`create`、`status`、JSON export 和 metadata-only trace 都只记录 provider/model/latency/retry/fallback 等 metadata，不导出 API key、完整 prompt、retrieved chunk 原文或 raw judge output。

Phase 4D 的 MCP 工具边界默认关闭。`MCP_TOOLS_MODE=metadata_only` 仅在 `GRAPH_MODE=agentic` 时启用本地 `resolve_source_metadata` 工具，工具继承 LangChain `BaseTool` 并通过 `ToolRegistry` 注入 graph。工具输入只包含 citation id、chunk id、source 和 chunk metadata keys；`status`、JSON export 与 metadata-only trace 只记录工具名、耗时、chunk/source、输入/输出摘要和错误摘要，不记录 chunk 原文、prompt、API key 或 raw tool payload。

Phase 4E 的 LangSmith 发送默认关闭。`TRACE_MODE=metadata_only` 负责生成本地 trace events；同时设置 `LANGSMITH_TRACING=true` 和 `LANGSMITH_API_KEY` 时，会将 step、provider/model、latency、retry、chunk_id/source、error summary 等 metadata 发送到 `LANGSMITH_PROJECT`。缺 key、关闭 tracing 或发送失败时只记录 `trace_delivery_summary`，不会改变 `create` 的任务状态，也不会导出 API key、prompt、article 正文、citation evidence 或 retrieved chunk 原文。

Phase 4G 的节点级模型路由默认关闭。`MODEL_ROUTING_MODE=global` 保持既有 `MODEL_PROVIDER` 和 `CRITIC_PROVIDER` 行为；`MODEL_ROUTING_MODE=node` 会读取 `MODEL_ROUTING_CONFIG` 指向的 YAML，使用 `nodes.grounded_writer.primary_model` 选择 writer provider/model，使用 `nodes.critic.primary_model` 选择 critic provider/model。`query_planner` 和 `context_grader` 本阶段仍是 rules-only，只进入 routing summary。`create`、`status` 和 JSON export 会包含 `routing_summary` 与 `budget_summary`，不会导出 API key、prompt 或 chunk 原文。

Phase 4H 的真实 MCP server adapter 默认关闭。`MCP_TOOLS_MODE=metadata_only` 继续使用本地 fake adapter；`MCP_TOOLS_MODE=server_metadata_only` 会通过 `MCP_SERVER_URL` 调用 server adapter。`MCP_ALLOWED_TOOLS` 控制工具白名单，未授权工具会记录 denied summary，不中断 `create`。MCP payload 和导出结果仍只包含 citation id、chunk id、source、metadata keys、耗时和错误摘要，不包含 chunk 原文、prompt、API key、citation evidence、article 或 raw MCP payload。

Phase 4I 的 LangSmith evaluation 发送默认关闭。`TRACE_MODE=metadata_only` 且 `LANGSMITH_EVALUATION=true`、`LANGSMITH_API_KEY` 配置完整时，`evaluate` 会将 evaluation report 的 case id、retrieval hit、citation accuracy、coverage、missing metadata 和 recommendations 发送到 `LANGSMITH_DATASET_NAME`。缺 key、关闭 evaluation 或发送失败时只记录 `evaluation_delivery_summary`，不影响本地 JSON evaluation report。发送内容不包含 API key、prompt、article、citation evidence 或 retrieved chunk 原文。

## 项目结构

- `PRD.md`：产品需求、阶段规划和验收标准。
- `AGENT.md`：Agent 职责、状态模型、工具边界和开发规范。
- `CHANGELOG.md`：版本发布摘要和验证记录。
- `docs/architecture.md`：LangChain / LangGraph 框架边界、Phase 1 临时实现和后续迁移方向。
- `docs/portfolio_story.md`：作品集项目说明，覆盖背景、技术选型、工程亮点和后续扩展。
- `docs/demo_script.md`：面试/答辩演示脚本，覆盖 `doctor`、`release-info`、`demo`、`evaluate` 和 Web Demo。
- `docs/deployment.md`：Web Demo 本地部署、端口切换和检查脚本说明。
- `docs/demo_video_script.md`：3-5 分钟作品集演示视频录制脚本。
- `docs/release_checklist.md`：合并、验证、demo、真实服务验收和交付检查清单。
- `docs/real_service_acceptance.md`：本地 demo、真实 Milvus/BGE、LangSmith evaluation 和可选 Provider 的手动验收指南。
- `config/models.yaml`：国内模型优先的路由策略配置草稿。
- `config/rag.yaml`：RAG 参数配置草稿。
- `examples/docs`：Phase 1 示例文档。
- `examples/golden_set.yaml`：最小 golden set 回归样例。
- `examples/portfolio_docs`：作品集演示文档。
- `examples/portfolio_golden_set.yaml`：作品集演示评估集。
- `src/studio/config.py`：`.env` / 环境变量配置读取，包括 Milvus、embedding 和后续模型 Provider 配置。
- `src/studio/demo.py`：本地 deterministic 一键 demo，串联 ingest、create、status、export 和 evaluation。
- `src/studio/doctor.py`：配置诊断报告，用于发布前和真实服务接入前检查启用项是否配置完整。
- `src/studio/release.py`：发布信息摘要，用于 `release-info` CLI 和交付核对。
- `src/studio/web`：FastAPI Web Demo，提供 API 和静态 dashboard。
- `scripts/run_web_demo.ps1`：本地启动 Web Demo 的 PowerShell 脚本。
- `scripts/run_checks.ps1`：发布前检查脚本。
- `src/studio/embeddings.py`：BGE embedding adapter，基于 LangChain HuggingFace integration。
- `src/studio/ingestion`：基于 LangChain document loaders、`Document` 和 text splitter 的文档加载与切分。
- `src/studio/vectorstores`：向量库 adapter 边界，包括本地 JSON fallback、Milvus adapter 和配置化 store factory。
- `src/studio/retrieval`：query planning、retriever、grader 和 reranker 边界。
- `src/studio/agents`：writer、citation verifier、rules critic 和 optional Judge provider 等 Agent 边界。
- `src/studio/llms`：模型路由器、deterministic fallback provider 和 OpenAI-compatible writer provider。
- `src/studio/mcp`：本地 MCP client placeholder、LangChain BaseTool 工具和 ToolRegistry。
- `src/studio/tracing.py`：LangSmith metadata-only trace sink 与发送状态摘要。
- `src/studio/runs.py`：本地 JSON run store 与 Markdown export。
- `src/studio/graph`：MVP 串行编排流程、Phase 4A LangGraph 条件检索循环和统一 critic 边界接入。
- `src/studio/evaluation`：golden set、retrieval parity、chunking A/B 与 RAG evaluation report 工具。
- `src/studio/smoke.py`：Milvus + BGE 端到端 smoke test。
- `tests`：切分、引用校验、golden set 和 MVP 工作流测试。

## Phase 1 验收口径

- `ingest` 能成功索引 `examples/docs`。
- `create` 能生成带 citation 的文章。
- 每个 citation 的 `chunk_id` 必须存在于本次 retrieved chunks。
- 每个 citation 的 `evidence_text` 必须是对应 chunk 原文子串。
- `examples/golden_set.yaml` 的 3 个样例必须全部通过。
- `.venv\Scripts\python.exe -m unittest discover -s tests` 必须通过。

## Phase 2A 当前验收口径

- `.env` 中配置 `VECTOR_STORE_BACKEND=milvus`、`MILVUS_URI`、`EMBEDDING_MODEL_NAME` 和 `EMBEDDING_DIMENSION` 后，`ingest` 能写入真实 Milvus。
- `create` 能从真实 Milvus 检索 chunks，并生成通过 citation verifier 的文章结果。
- `collections` 能显示 Milvus collection 的 chunk 数、URI、向量字段、主键字段、metric 和 metadata 字段。
- `smoke-milvus` 能完成 BGE embedding -> Milvus 写入 -> 检索 top hit -> 清理测试 collection 的端到端验证。
- `VECTOR_STORE_BACKEND=local` 仍保留 Phase 1 JSON fallback 行为，用于离线测试和回归。

## Phase 2B 当前验收口径

- `.env` 中配置 `MODEL_PROVIDER=deepseek`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_API_KEY` 和 `DEEPSEEK_MODEL_NAME` 后，`create` 会通过 DeepSeek provider 生成内容。
- 未配置 DeepSeek 或 `MODEL_PROVIDER=local` 时，`create` 继续使用 deterministic writer。
- DeepSeek 结构化输出失败最多按 `MODEL_MAX_RETRIES` 重试，仍失败则降级 deterministic writer，并记录 model call summary。
- `create` 输出包含 `task_id` 和 `status`，并将任务结果保存到 `RUNS_DIR`。
- `status` / `export` 可读取本地 run；metadata-only trace 不记录 API key、完整 prompt 或 retrieved chunk 原文。

## Phase 2C 当前验收口径

- `ingest` 能加载 PDF 并返回 `pdf_reports` 解析质量报告。
- PDF chunk metadata 包含 `source`、`title`、`file_type`、`page`、`section` 和稳定 `chunk_id`。
- 空白 PDF 页会记录到 `empty_pages`，不会写入索引。
- 损坏 PDF 会记录到 `failed_documents` 和 failed `pdf_reports`，不影响同目录其他文件索引。
- local JSON backend 和 Milvus backend 都能保留 PDF page/section metadata。

## Phase 3A 当前验收口径

- `verify_citations` 保持布尔兼容，同时新增 citation report，能区分 missing chunk、empty evidence、evidence not in chunk 和 weak support warning。
- Context Grader 输出 relevance、coverage、source coverage、missing terms 和 needs_more_context。
- Quality report 输出 QualityScores、rewrite_required、next_action 和 summary。
- `create`、`status`、`export --format markdown|json` 都能展示或导出质量结果。
- Golden set 扩展到至少 5 个 cases，并输出每个 case 的 retrieval hit、citation accuracy、coverage 和 failures。

## Phase 3B 当前验收口径

- `.env` 支持 `RERANKER_PROVIDER`、`RERANKER_MODEL_NAME`、`RERANKER_TOP_N` 和 `RERANKER_CANDIDATE_MULTIPLIER`。
- `RERANKER_PROVIDER=none` 时保持现有检索排序。
- `RERANKER_PROVIDER=bge` 时使用 BGE CrossEncoder rerank，失败时降级 identity 排序。
- `create`、`status`、JSON export 和 metadata-only trace 都包含 rerank summary，但不记录 query 或 chunk 原文。
- Golden set case result 可标记 rerank provider 和 fallback 状态。

## Phase 3C 当前验收口径

- `.env` 支持 `CHUNKING_STRATEGY=recursive|semantic`，默认 recursive，保持既有 ingest 行为。
- semantic chunking 使用 deterministic paragraph grouping，不下载额外模型，不依赖真实 embedding 服务。
- chunk metadata 会包含 `chunking_strategy`，并保留 `source`、`section`、`chunk_id`、PDF page 等既有字段。
- `studio.evaluation.compare_chunking_strategies(...)` 可对同一文档集和 golden set 分别运行 recursive/semantic collection，并返回 per-strategy golden report、chunk_count 和 winner。

## Phase 3D 当前验收口径

- `studio.evaluation.run_evaluation_report(...)` 可将 golden set 结果汇总为标准 JSON report。
- `evaluate --golden-set <path> --collection <name>` 可输出 collection 级 RAG 评估报告。
- `evaluate-chunking --path <docs> --golden-set <path> --collection-prefix <name>` 可输出 recursive vs semantic A/B 报告。
- 报告包含 passed cases、average coverage、average citation accuracy、failures、recommendations、per-case missing sources/chunk ids/terms 和 rerank metadata。
- 报告不包含 API key、prompt 全文或 retrieved chunk 原文。

## Phase 4A 当前验收口径

- `.env` 支持 `GRAPH_MODE=mvp|agentic` 和 `MAX_RETRIEVAL_ITERATIONS`，默认仍为 `mvp`。
- `run_agentic_graph(...)` 使用 LangGraph `StateGraph` 表达 plan/retrieve/grade/write/verify 流程。
- context 足够时一轮停止并记录 `stop_reason="context_sufficient"`；context 不足时生成补充查询，达到上限后记录 `stop_reason="max_iterations"`。
- 多轮检索结果按 `chunk_id` 去重，并保留最高 score 的 chunk。
- `create`、`status`、JSON export 和 metadata-only trace 都能保留 agentic loop metadata，但不导出 API key、prompt 全文或 retrieved chunk 原文。

## Phase 4B 当前验收口径

- `.env` 支持 `CRITIC_PROVIDER=rules|deepseek`、`CRITIC_MODEL_NAME` 和 `CRITIC_MAX_RETRIES`，默认仍为 `rules`。
- `CRITIC_PROVIDER=rules` 保持现有 deterministic quality report，不调用真实模型。
- `CRITIC_PROVIDER=deepseek` 使用 OpenAI-compatible DeepSeek endpoint 和 LangChain `ChatOpenAI`，结构化解析失败或调用失败后降级 rules-only。
- MVP graph 和 agentic graph 都通过统一 critic boundary 返回 `quality_report` 和 `judge_summary`。
- `create`、`status`、JSON export 和 metadata-only trace 都包含 judge metadata，但不导出 API key、完整 prompt、retrieved chunk 原文或 raw judge output。

## Phase 4C 当前验收口径

- `.env` 支持 `MODEL_PROVIDER=local|deepseek|qwen|doubao`、`QWEN_MODEL_NAME` 和 `DOUBAO_MODEL_NAME`，默认仍为 `local`。
- Qwen / 豆包 writer 都通过 LangChain `ChatOpenAI` 的 OpenAI-compatible endpoint 接入，base URL、API key 和 model name 只从 `.env` / 环境变量读取。
- 结构化输出解析失败或 citation evidence 不匹配时按 `MODEL_MAX_RETRIES` 重试，仍失败则降级 deterministic writer，并记录 fallback summary。
- `create`、`status`、JSON export 和 metadata-only trace 继续只保留 provider/model/latency/retry/fallback metadata，不导出 API key、完整 prompt 或 retrieved chunk 原文。

## Phase 4D 当前验收口径

- `.env` 支持 `MCP_TOOLS_MODE=off|metadata_only`，默认仍为 `off`。
- `GRAPH_MODE=mvp` 不调用工具；`GRAPH_MODE=agentic` 且 `MCP_TOOLS_MODE=metadata_only` 时调用 `resolve_source_metadata`。
- 工具通过 LangChain `BaseTool` 和 `ToolRegistry` 接入，工具失败只记录 failed summary，不中断 `create`。
- `ArticleResult`、run store、`status`、JSON export 和 metadata-only trace 都包含工具调用 metadata；Markdown export 不展示 raw tool output。
- 工具调用不记录 chunk 原文、prompt、API key 或 raw payload，工具返回内容也不参与路由决策或文章改写。

## Phase 4E 当前验收口径

- `.env` 支持 `LANGSMITH_TRACING`、`LANGSMITH_API_KEY`、`LANGSMITH_PROJECT` 和可选 `LANGSMITH_ENDPOINT`。
- `TRACE_MODE=off` 时不生成 trace events，也跳过 LangSmith 发送。
- `TRACE_MODE=metadata_only` 且 LangSmith 配置完整时，trace sink 只发送 metadata-only payload。
- 缺少 key、关闭 tracing 或 LangSmith client 失败时记录 `trace_delivery_summary`，不影响 `create` 成功。
- `status` 和 JSON export 包含 trace delivery summary；Markdown export 不展示 LangSmith 发送细节。

## Phase 4F 当前验收口径

- `collections` 输出包含 vector field、primary key、metric、index type、index params 和 metadata fields。
- `drop-collection --collection <name> --yes` 可删除 local JSON 或 Milvus collection，并返回 `CollectionOperationReport`。
- `reset-collection --collection <name> --yes` 以显式 drop 方式清空 collection，方便重新 ingest。
- 缺少 `--yes` 时删除类命令会拒绝执行；不存在的 collection 会返回清晰失败报告。
- Milvus drop 使用 `MilvusClient.drop_collection`；local backend 只删除安全转换后的索引文件。

## Phase 4G 当前验收口径

- `.env` 支持 `MODEL_ROUTING_MODE=global|node` 和 `MODEL_ROUTING_CONFIG`，默认 `global`。
- `config/models.yaml` 可解析 provider priority、max budget 和 per-node primary/fallback model 配置。
- `MODEL_ROUTING_MODE=node` 时，`grounded_writer` 可按节点模型选择 writer provider，`critic` 可按节点模型选择 DeepSeek Judge 或降级 rules。
- `query_planner` 与 `context_grader` 本阶段只记录 rules-only route metadata，不调用真实模型。
- `create`、`status` 和 JSON export 包含 routing/budget summary，摘要不包含 API key、prompt 或 chunk 原文。

## Phase 4H 当前验收口径

- `.env` 支持 `MCP_SERVER_URL`、`MCP_ALLOWED_TOOLS` 和 `MCP_TIMEOUT_SECONDS`。
- `MCP_TOOLS_MODE=metadata_only` 保持本地 fake adapter；`server_metadata_only` 使用 server-backed adapter。
- `ToolPermissionPolicy` 只允许白名单工具，拒绝时记录 denied `ToolCallSummary` 且不中断主流程。
- MCP server 调用异常、超时或非法响应会记录 failed summary，不影响文章生成、citation report 或 quality report。
- `status` 和 JSON export 包含工具数量、失败数量、拒绝数量和白名单摘要，但不包含 raw MCP payload、chunk 原文或密钥。

## Phase 4I 当前验收口径

- `.env` 支持 `LANGSMITH_EVALUATION` 和 `LANGSMITH_DATASET_NAME`。
- `LANGSMITH_EVALUATION=false` 或缺少 key 时，evaluation 发送会 skipped，不影响 `evaluate` 输出。
- `LANGSMITH_EVALUATION=true` 且 `TRACE_MODE=metadata_only` 时，evaluation sink 只提交 case-level metadata。
- LangSmith dataset/example payload 不包含 API key、prompt、article、citation evidence 或 retrieved chunk 原文。
- `evaluate` JSON report 包含 `evaluation_delivery_summary`，记录 submitted/skipped/failed 状态和 submitted case 数。

## Phase 5 当前验收口径

- `demo` 命令可以在不依赖真实模型和外部服务的情况下完成 ingest -> create -> status -> export -> evaluate 的端到端 smoke。
- `release-info` 命令返回当前版本、发布状态、默认模式、验证命令和发布文档入口。
- `doctor` 命令返回配置诊断报告，帮助在运行真实服务前发现缺失的 Milvus、embedding、模型、LangSmith 或 MCP 配置。
- demo 输出只返回摘要字段：collection、topic、task_id、ingest/status/export/evaluation summary，不泄露 chunk 原文、prompt、API key 或完整生成正文。
- `docs/real_service_acceptance.md` 覆盖本地 demo、Milvus/BGE smoke、真实 collection 工作流、LangSmith evaluation 和可选真实 Provider 的手动验收路径。
- `docs/release_checklist.md` 和 `CHANGELOG.md` 固化内部发布交付步骤和版本记录。
- Phase 5 不改变默认生产行为；`MODEL_PROVIDER=local`、`CRITIC_PROVIDER=rules`、`GRAPH_MODE=mvp`、`MCP_TOOLS_MODE=off` 仍是稳定默认值。

## 下一步实现方向

1. 收尾可选项：打 tag / PR、补真实服务演示录屏、增加 UI 或运维仪表盘。
