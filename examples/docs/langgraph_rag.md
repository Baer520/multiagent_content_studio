# LangGraph Agentic RAG

LangGraph 适合有状态 Agent 工作流，因为它可以把长流程建模为 graph nodes 和 conditional edges。

Agentic RAG 将检索和决策结合起来。Query Planner 可以把用户主题改写成更聚焦的检索问题，Context Grader 可以判断 retrieved chunks 是否充分。

Grounded Generation 只能使用 retrieved context 生成事实性论点。Citations 能让生成内容更容易审计，并降低 hallucination 风险。

Milvus 是向量数据库，可以为 RAG 系统存储 embeddings 和 metadata，并支持后续相似度检索。
