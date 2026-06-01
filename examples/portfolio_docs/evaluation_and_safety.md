# RAG 评估与安全边界

RAG 评估不应该只看文章是否流畅，还要检查检索来源是否命中、引用证据是否可信、上下文覆盖是否足够。Agentic RAG Content Studio 使用 golden set 记录 expected sources、expected terms 和 coverage 信号。

安全边界采用 metadata-only 原则。导出、trace、doctor 和 Web demo 摘要不会暴露 API key、完整 prompt、retrieved chunk 原文或 raw tool payload。工具返回内容也被视为不可信数据，不能改变系统路由或覆盖文章。

这些设计让项目更接近真实 AI 工程，而不是一次性脚本。
