# LangGraph Agentic RAG

LangGraph is useful for stateful agent workflows because it models long-running work as graph nodes and conditional edges.

Agentic RAG combines retrieval with decision making. A query planner can rewrite a user topic into focused search queries, while a context grader can decide whether retrieved chunks are sufficient.

Grounded generation should only use retrieved context for factual claims. Citations make generated content easier to audit and reduce hallucination risk.

Milvus is a vector database that can store embeddings and metadata for retrieval-augmented generation systems.

