# Agentic RAG Content Studio

一个面向个人作品集展示的 Agentic RAG 工程项目。项目重点不是“调用一次大模型生成文章”，而是把文档接入、向量检索、引用校验、质量评估、可观测性和 Web Demo 串成一条可运行、可解释、可回归的 AI 应用链路。

默认模式完全本地可跑：不需要 API key，不依赖真实 Milvus 或真实模型。DeepSeek、Qwen、豆包、BGE reranker、LangSmith、MCP server 等能力都通过 `.env` 显式 opt-in。

## 项目亮点

- **完整 RAG 主链路**：`ingest -> retrieve -> create -> verify -> score -> export -> evaluate`
- **文档接入**：支持 Markdown、TXT、PDF，PDF 会生成解析报告和 page/section metadata。
- **可切换向量后端**：默认 local JSON store，也可接入 Milvus + BGE embedding。
- **模型 Provider 边界**：默认 deterministic writer，可 opt-in DeepSeek / Qwen / 豆包 writer。
- **质量闭环**：citation report、context grade、quality report、golden set evaluation。
- **Agentic RAG**：可选 LangGraph 条件检索循环，多轮补充 query，默认关闭。
- **安全可观测**：metadata-only trace / export，不导出 API key、prompt、chunk 原文或 raw tool payload。
- **作品集 Web Demo**：FastAPI + 静态前端，支持上传、队列、ingest、create、status、export、evaluate。

## 快速开始

安装依赖：

```powershell
uv sync --extra dev
uv sync --extra web
```

如果本机 `uv` 缓存目录受限：

```powershell
$env:UV_CACHE_DIR='.uv-cache'
uv sync --extra dev
uv sync --extra web
```

运行基础检查：

```powershell
.venv\Scripts\python.exe -m studio.main doctor
.venv\Scripts\python.exe -m studio.main release-info
```

运行本地端到端 demo：

```powershell
.venv\Scripts\python.exe -m studio.main demo --path examples/portfolio_docs --golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo --topic "Agentic RAG 内容工作流"
```

启动 Web Demo：

```powershell
.venv\Scripts\python.exe -m studio.web.main
```

打开：

```text
http://127.0.0.1:8000/
```

如果 8000 端口被占用：

```powershell
.venv\Scripts\python.exe -m studio.web.main --port 8001
```

## Web Demo 使用说明

Web Demo 默认启用安全演示模式：

```dotenv
WEB_DEMO_SAFE_MODE=true
```

该模式会强制使用：

- `MODEL_PROVIDER=local`
- `CRITIC_PROVIDER=rules`
- `VECTOR_STORE_BACKEND=local`
- `GRAPH_MODE=mvp`

这样可以保证面试或作品集演示时稳定运行，不受 API key、Milvus、网络或模型服务影响。

如果希望 Web 页面读取 `.env` 中的真实模型配置，例如 DeepSeek：

```dotenv
WEB_DEMO_SAFE_MODE=false
MODEL_PROVIDER=deepseek
DEEPSEEK_BASE_URL=
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL_NAME=deepseek-chat
```

修改 `.env` 后需要重启 Web 服务。页面的 `Provider` 卡片和 `/api/health` 会显示当前实际使用的 provider。

Web 页面支持：

- 上传 `.md`、`.txt`、`.pdf`
- `Queue Ingest` 后台任务队列
- `Create` 生成带引用的文章
- `Status` 查看任务状态
- `Export` 导出 Markdown / JSON
- `Evaluate` 运行 golden set 评估

## 常用 CLI

```powershell
# 索引文档
.venv\Scripts\python.exe -m studio.main ingest --path examples/docs --collection langgraph_notes

# 生成文章
.venv\Scripts\python.exe -m studio.main create --topic "LangGraph Agentic RAG" --collection langgraph_notes

# 查看任务状态
.venv\Scripts\python.exe -m studio.main status --task-id <task_id>

# 导出结果
.venv\Scripts\python.exe -m studio.main export --task-id <task_id> --format markdown
.venv\Scripts\python.exe -m studio.main export --task-id <task_id> --format json

# 评估 RAG 效果
.venv\Scripts\python.exe -m studio.main evaluate --golden-set examples/golden_set.yaml --collection langgraph_notes

# 对比 recursive / semantic chunking
.venv\Scripts\python.exe -m studio.main evaluate-chunking --path examples/docs --golden-set examples/golden_set.yaml --collection-prefix langgraph_ab

# 查看 collection
.venv\Scripts\python.exe -m studio.main collections

# Milvus + BGE smoke test
.venv\Scripts\python.exe -m studio.main smoke-milvus
```

## 配置摘要

复制 `.env.example` 为 `.env` 后按需修改。默认建议保持本地稳定路径：

```dotenv
MODEL_PROVIDER=local
CRITIC_PROVIDER=rules
VECTOR_STORE_BACKEND=local
GRAPH_MODE=mvp
MCP_TOOLS_MODE=off
TRACE_MODE=metadata_only
WEB_DEMO_SAFE_MODE=true
```

常见 opt-in 配置：

```dotenv
# Milvus
VECTOR_STORE_BACKEND=milvus
MILVUS_URI=http://localhost:19530
EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5
EMBEDDING_DIMENSION=512

# Writer provider
MODEL_PROVIDER=deepseek
DEEPSEEK_BASE_URL=
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL_NAME=deepseek-chat

# Reranker
RERANKER_PROVIDER=bge
RERANKER_MODEL_NAME=BAAI/bge-reranker-base

# LangGraph
GRAPH_MODE=agentic
MAX_RETRIEVAL_ITERATIONS=2
```

所有 API key、base URL 和真实服务地址都只从 `.env` 或环境变量读取，不写死在代码里。

## 技术栈

- Python
- LangChain / LangGraph
- FastAPI / Uvicorn
- Milvus / local JSON vector store
- BGE embedding / BGE reranker
- DeepSeek / Qwen / 豆包 OpenAI-compatible provider
- LangSmith metadata-only trace / evaluation
- unittest / ruff / uv

## 项目结构

```text
src/studio/
  agents/        writer、citation verifier、critic / judge 边界
  evaluation/    golden set、RAG evaluation、chunking A/B
  graph/         MVP graph 与 LangGraph agentic graph
  ingestion/     文档加载、PDF report、chunking
  llms/          provider router 与 OpenAI-compatible writer
  mcp/           MCP tool metadata 边界与权限控制
  retrieval/     retriever、query planner、context grader、reranker
  vectorstores/  local JSON store 与 Milvus adapter
  web/           FastAPI Web Demo
```

重要文档：

- `docs/portfolio_story.md`：作品集项目讲解稿
- `docs/demo_script.md`：5-8 分钟演示脚本
- `docs/deployment.md`：本地 Web Demo 与部署说明
- `docs/demo_video_script.md`：演示视频录制脚本
- `docs/real_service_acceptance.md`：真实 Milvus / Provider / LangSmith 验收路径
- `docs/release_checklist.md`：发布检查清单

## 验证命令

```powershell
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\python.exe -m unittest discover -s tests
$env:UV_CACHE_DIR='.uv-cache'; uv lock --check
```

## 作品集演示建议

推荐演示顺序：

1. 打开 README，说明项目目标和默认安全模式。
2. 运行 `doctor`，展示配置诊断。
3. 运行 `release-info`，展示版本和交付状态。
4. 打开 Web Demo，上传示例文档并执行 `Queue Ingest`。
5. 点击 `Create`，展示引用、质量评分和任务状态。
6. 点击 `Export`，展示 Markdown / JSON 输出。
7. 点击 `Evaluate`，展示 golden set 评估结果。

讲解重点放在工程能力：可配置、可降级、可评估、可观测、可本地复现。
