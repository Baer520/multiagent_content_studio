# Agentic RAG 内容工作流

Agentic RAG 内容工作流把检索、引用、质量评分和评估报告放在同一条链路里。系统先读取本地文档，再生成带 citation 的文章草稿，随后用 deterministic rules 检查 evidence 是否来自检索片段。

这个流程适合个人作品集展示，因为它不只展示模型生成能力，还展示工程可靠性：任务持久化、metadata-only trace、fallback summary 和 golden set evaluation 都可以被复查。

在默认配置下，项目使用 local deterministic writer 和 rules critic，因此不用 API key 也能稳定运行。真实 DeepSeek、Qwen、豆包、Milvus、LangSmith 和 MCP server 都通过 `.env` 显式开启。
