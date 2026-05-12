# Architecture Boundary

本文档补充 `PRD.md` 和 `AGENT.md` 的架构边界，重点约束后续开发必须限定在 LangChain / LangGraph 应用框架内。

## 框架边界

- LangChain 表达 RAG building blocks：document loader、text splitter、retriever、vector store、chat model、prompt、runnable、tool 和 callback / trace 边界。
- LangGraph 表达工作流：state、node、edge、conditional routing、loop、checkpoint 和 human-in-the-loop。
- 项目可以为 Phase 1 使用本地 fallback，但 fallback 必须是 adapter 或 placeholder，接口方向要能迁移到 LangChain / LangGraph 原生抽象。
- 所有 LLM 调用必须经由 `langchain_core` `Runnable`；所有外部工具必须继承 `BaseTool` 并注册到 `ToolRegistry`；所有向量操作必须优先使用 `langchain_community.vectorstores` 或 `langchain_*` 官方集成。

## Phase 1 临时实现

- `run_mvp_graph` 是串行 MVP 编排，只用于验证 `retrieve -> write -> verify` 链路，目标是迁移到 LangGraph `StateGraph`。
- 当前 `Retriever` 是 LangChain Retriever-compatible adapter，不能继续扩展成独立检索框架。
- 当前 deterministic writer 是 LangChain `ChatModel` / `Runnable` compatible fallback，真实模型接入时应收敛到 LangChain 模型接口。
- 当前 JSON store 是 LangChain `VectorStore`-compatible fallback，Phase 2 Milvus 接入应优先使用 LangChain Milvus adapter 或保持等价边界。

## 后续迁移方向

1. 将 MVP 编排迁移为 LangGraph `StateGraph`，用 graph state 显式承载 topic、retrieved chunks、draft、citations 和 verification report。
2. 将检索链路收敛为 LangChain retriever / runnable 组合，逐步加入 Milvus、embedding、rerank 和 context compression。
3. 将模型调用收敛到 LangChain chat model / runnable 接口，`ModelRouter` 只负责策略选择，不直接变成模型框架。
4. 将 MCP 工具调用纳入 LangGraph Tool Node 或等价 node，工具输出必须进入 state 并作为不可信数据处理。
5. 需要记忆时优先 `ConversationBufferMemory` / `PostgresChatMessageHistory`；需要检索时先评估 `PGVector` 或 `Chroma`；需要简单 Agent 时使用 `create_react_agent`；需要并行时使用 `RunnableParallel` 或 LangGraph `StateGraph`。

## 禁止事项

- 禁止新增绕开 LangChain / LangGraph 的长期自定义 graph、agent、retriever、LLM 或 tool 框架。
- 禁止直接调用 OpenAI / Anthropic 原生 SDK，除非 LangChain 尚未覆盖且已通过隔离 adapter 记录原因。
- 禁止手写 HTTP 调用替代 `langchain_community.chat_models`，禁止用裸 SQL 替代 `SQLDatabaseChain`，禁止用手写文件读写替代 `DocumentLoader`。
- 禁止把 Phase 1 fallback 描述为最终架构能力。
- 禁止让 MCP 工具、模型 provider 或 retriever 直接改变全局流程；流程控制必须归 LangGraph graph 管理。
- 禁止在文档中把 Milvus、真实 embedding、真实 LLM、LangSmith trace 或 LangGraph 条件路由写成已实现能力，除非代码和测试已经落地。
