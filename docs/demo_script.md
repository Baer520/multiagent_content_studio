# 作品集演示脚本

这份脚本用于面试、答辩或项目讲解。目标是在 5-8 分钟内讲清楚项目价值，并跑通一个稳定 demo。

## 1. 开场：项目是什么

一句话介绍：

> Agentic RAG Content Studio 是一个 Agentic RAG 内容创作系统，重点展示文档接入、向量检索、引用校验、质量评估、评估报告和 metadata-only 安全边界。

强调它不是单纯的 prompt demo，而是工程化 AI 应用。

## 2. 发布信息

```powershell
.venv\Scripts\python.exe -m studio.main release-info
```

讲解要点：

- 当前版本和内部 Alpha 状态。
- 默认安全模式：`MODEL_PROVIDER=local`、`CRITIC_PROVIDER=rules`、`GRAPH_MODE=mvp`。
- 发布文档入口：README、CHANGELOG、release checklist、real service acceptance guide。

## 3. 配置诊断

```powershell
.venv\Scripts\python.exe -m studio.main doctor
```

讲解要点：

- `doctor` 用来在真实服务运行前检查 `.env`。
- 默认 local deterministic 配置应返回 `status="ok"`。
- 如果启用 Milvus、真实模型、LangSmith 或 MCP server，但缺少 URI/API key/embedding 维度，会提前报 error。

## 4. 一键本地 Demo

```powershell
.venv\Scripts\python.exe -m studio.main demo --path examples/portfolio_docs --golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo --topic "Agentic RAG 内容工作流"
```

讲解要点：

- 这条命令串联 ingest、create、status、export 和 evaluate。
- 输出包含 `task_id`、`status`、`exports` 和 `evaluation` 摘要。
- demo 输出不包含 chunk 原文、prompt 或 API key，适合作为安全展示入口。

## 5. 评估报告

```powershell
.venv\Scripts\python.exe -m studio.main evaluate --golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo
```

讲解要点：

- `evaluate` 用 golden set 判断检索命中、citation accuracy 和 coverage。
- 如果接入 reranker 或 semantic chunking，可以用同一评估口径比较效果。

## 6. Web Demo

```powershell
.venv\Scripts\python.exe -m studio.web.main
```

打开 `http://127.0.0.1:8000`。

如果提示 8000 端口已被占用，说明已有 Web Demo 在运行，可以直接打开当前页面；或者换一个端口：

```powershell
.venv\Scripts\python.exe -m studio.web.main --port 8001
```

讲解要点：

- 页面提供 `release-info`、`doctor`、一键 `/api/demo` 和完整工作流按钮。
- 如果想展示拆分链路，按顺序点击 `Ingest`、`Create`、`Status`、`Export Markdown`、`Evaluate`。
- 右侧摘要卡会展示 `task_id`、任务状态、质量评分和 evaluation 通过数。
- Web demo 默认使用 local deterministic 路径，不依赖真实模型，避免现场网络或 key 问题。
- API 路径也支持 ingest、create、status、export 和 evaluate，方便说明前后端分层。

## 7. 收尾说明

最后强调三点：

- 这个项目展示的是 AI 工程能力：可配置、可评估、可追踪、可降级。
- 默认路径可离线回归，真实服务通过 `.env` opt-in。
- 后续可以继续扩展 Web 上传、任务队列、部署脚本和演示视频。
