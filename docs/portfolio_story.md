# 作品集说明：Agentic RAG Content Studio

## 项目定位

Agentic RAG Content Studio 是一个面向内容创作场景的 Agentic RAG 工程项目。它不是只演示“调用一次大模型生成文章”，而是把真实 RAG 系统里容易被忽略的工程环节串起来：文档接入、PDF 解析报告、向量检索、citation 校验、质量评分、评估报告、metadata-only trace、模型 provider fallback 和发布前配置诊断。

这个项目适合作为个人作品集展示，因为它覆盖了 AI 应用从原型到内部 Alpha 的完整路径：能本地离线跑通，也能 opt-in 接入 Milvus、BGE、DeepSeek/Qwen/豆包、LangSmith 和 MCP metadata 工具。

## 解决的问题

普通 RAG demo 常见问题是结果不可解释、引用不可验证、配置容易写死、真实服务失败后不清楚原因。这个项目围绕这些问题做了工程化处理：

- 生成结果带 `citations`，并验证 `evidence_text` 是否来自检索 chunk。
- `create` 结果会持久化到本地 run store，可通过 `status` 和 `export` 复查。
- `evaluate` 输出 golden set 评估报告，用 coverage 和 citation accuracy 衡量效果。
- `doctor` 在运行前检查 Milvus、embedding、模型 provider、LangSmith 和 MCP 配置。
- 默认使用 local deterministic 路径，真实模型和外部服务都必须显式 opt-in。

## 技术选型

- LangChain：文档加载、文本切分、模型边界和工具集成。
- LangGraph：可选 agentic retrieval loop，支持 query planning、context grading 和条件补充检索。
- Milvus + BGE：真实向量库和中文 embedding 接入路径。
- FastAPI：作品集 Web demo 的轻量 API 层。
- LangSmith：metadata-only trace/evaluation 发送边界。
- unittest + ruff + uv：稳定回归、代码质量和依赖锁定。

## 工程亮点

- 安全边界清晰：API key、prompt、chunk 原文和 raw tool payload 不进入 trace/export/doctor/demo 摘要。
- 可替换 provider：writer 支持 local、DeepSeek、Qwen、豆包；critic 支持 rules 和 DeepSeek Judge。
- 可评估：golden set、chunking A/B、rerank summary 和 quality report 都能进入 evaluation report。
- 可演示：`release-info`、`doctor`、`demo` 和 FastAPI dashboard 让项目更容易被面试官快速理解。

## 演示命令

```powershell
.venv\Scripts\python.exe -m studio.main release-info
.venv\Scripts\python.exe -m studio.main doctor
.venv\Scripts\python.exe -m studio.main demo --path examples/portfolio_docs --golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo --topic "Agentic RAG 内容工作流"
.venv\Scripts\python.exe -m studio.main evaluate --golden-set examples/portfolio_golden_set.yaml --collection portfolio_demo
.venv\Scripts\python.exe -m studio.web.main
```

## 后续扩展

如果继续产品化，优先方向不是继续堆 provider，而是增加任务队列、Web 上传文档、运行记录列表、部署脚本和真实演示视频。这样项目会从“技术能力展示”进一步变成“可用产品雏形”。
