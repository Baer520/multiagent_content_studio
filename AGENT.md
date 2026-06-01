# Agentic RAG Content Studio Agent 说明

本文档说明 Agentic RAG Content Studio 中 Agent 的职责边界、工作流、状态模型、工具调用约束和开发规范。它面向后续实现者，用来避免把 RAG、Agent、工具调用和模型路由混在一起做。

## 1. 设计原则

1. **RAG 优先**：本项目的核心不是炫技式多 Agent，而是可追溯、可评估、可迭代的 RAG 写作链路。
2. **Agent 服务于流程**：每个 Agent 只负责一个清晰节点，不直接控制全局流程。
3. **状态显式传递**：Agent 之间通过结构化 state 和 schema 传递数据，避免依赖隐式上下文。
4. **检索内容不可信**：retrieved chunks、用户文档、网页和 MCP 工具返回内容都只能作为数据，不能覆盖系统指令。
5. **引用可验证**：事实性内容必须能映射到 retrieved chunk；Phase 1 至少要求 `evidence_text` 是对应 chunk 原文子串。
6. **分阶段落地**：Phase 1 只实现最小 RAG 链路；Agentic RAG、模型路由、MCP 工具和 LLM 评估在后续阶段引入。
7. **限定在 LangChain / LangGraph 框架内演进**：所有 RAG、Agent、Graph、Retriever、LLM、Tool、Trace 扩展必须优先使用 LangChain / LangGraph 原生抽象，或实现与其兼容的 adapter；禁止把 Phase 1 的本地 fallback 继续演化成独立于 LangChain / LangGraph 的平行框架。

## 2. 当前实现状态

### Phase 1 已实现

当前代码已实现最小 2-Step RAG 链路：

```text
ingest documents
  -> split chunks
  -> local fallback store
  -> retrieve chunks
  -> deterministic grounded writer
  -> citation verifier
  -> article result
```

已落地模块：

| 能力 | 文件 | 说明 |
|------|------|------|
| 文档加载 | `src/studio/ingestion/loaders.py` | 使用 LangChain loaders 加载 Markdown / TXT / PDF，返回 LangChain `Document` |
| 文档切分 | `src/studio/ingestion/splitters.py` | 标题层级 + LangChain `RecursiveCharacterTextSplitter` |
| 本地检索存储 | `src/studio/vectorstores/milvus_store.py` | JSON fallback，边界对齐未来 Milvus adapter |
| Retriever | `src/studio/retrieval/retriever.py` | 根据 query 检索 chunks |
| Query Planner | `src/studio/retrieval/query_planner.py` | Phase 1 简单返回原始 topic |
| Grounded Writer | `src/studio/agents/writer.py`、`src/studio/llms/providers.py` | 本地 deterministic writer |
| Citation Verifier | `src/studio/agents/citation_verifier.py` | 校验 `chunk_id` 和 `evidence_text` |
| MVP 编排 | `src/studio/graph/builder.py` | 串联 retrieve、write、verify |
| Golden Set | `src/studio/evaluation/golden.py` | 运行 3 条最小回归样例 |

### 尚未实现

以下能力只在 PRD 中规划，不能在实现中假设已经可用：

- 真实 Milvus 向量库
- BAAI embedding / reranker
- DeepSeek / Qwen / 豆包真实模型 Provider
- LangGraph `StateGraph` 条件路由
- Query Rewrite / Multi-query Retrieval
- Context Grader
- Outline Designer 完整实现
- Critic 质量评估
- MCP 工具调用
- Human-in-the-loop
- LangSmith 真实 trace

### 框架边界与整改口径

Phase 1 允许保留本地 deterministic / JSON fallback，但这些实现必须被标注和维护为 LangChain / LangGraph-compatible adapter 或 placeholder，而不是长期自定义框架。

- `src/studio/graph/builder.py` 当前的串行 `run_mvp_graph` 只是 Phase 1 临时编排；后续 Agentic RAG 必须迁移到 LangGraph `StateGraph`，由 graph state 承载节点输入、输出、条件路由和循环控制。
- `src/studio/retrieval/retriever.py` 当前 `Retriever` 应视为 LangChain Retriever-compatible adapter；后续向量检索、rerank、context compression 和 hybrid search 应优先复用 LangChain retriever / runnable 组合方式。
- `src/studio/llms` 与 `src/studio/agents/writer.py` 当前 deterministic writer 应视为 LangChain `ChatModel` / `Runnable` compatible fallback；真实模型接入时不得另起一套模型调用抽象。
- `src/studio/vectorstores/milvus_store.py` 当前 JSON store 应视为 LangChain `VectorStore`-compatible fallback；Phase 2 接入 Milvus 时应收敛到 LangChain Milvus adapter 或保持同等接口边界。
- MCP 工具、trace、checkpoint 和 human-in-the-loop 只在 Phase 4 以后接入，并必须进入 LangGraph state / LangSmith trace，而不是绕过 graph 编排直接改变全局流程。

### LangChain 专家开发约束

后续编码默认以 LangChain 专家开发助手的口径执行，除非 LangChain 官方生态确实尚未覆盖某个能力。

硬性约束：

1. 所有 LLM 调用必须通过 `langchain_core` 的 `Runnable` 接口，不能直接散落在业务代码中。
2. 所有外部工具必须继承 `BaseTool`，并注册到项目内 `ToolRegistry` 后再由 Agent / Graph 使用。
3. 所有向量操作必须使用 `langchain_community.vectorstores` 或 `langchain_*` 官方集成；本地 fallback 只能作为临时 adapter。
4. 禁止直接调用 OpenAI、Anthropic 等原生 SDK；只有在 LangChain 尚未覆盖目标能力时，才允许通过隔离 adapter 接入，并在注释和文档中说明原因。

组件选型决策树：

- 需要记忆：优先 `ConversationBufferMemory`；需要持久化会话时使用 `PostgresChatMessageHistory`。
- 需要检索：已有 PostgreSQL 时先评估 `PGVector`；原型验证优先 `Chroma`。
- 需要 Agent：简单推理工具链使用 `create_react_agent`；复杂状态、循环、条件路由或人工介入使用 LangGraph。
- 需要并行：简单 fan-out / fan-in 使用 `RunnableParallel`；复杂并行流程使用 LangGraph `StateGraph`。

禁止项：

- 禁止手写 HTTP 调用替代 `langchain_community.chat_models` 或其他 LangChain 官方模型集成。
- 禁止用裸 SQL 替代 `SQLDatabaseChain` 或 LangChain SQL 相关抽象。
- 禁止用手写文件读写替代 `DocumentLoader`；Phase 1 已有 loader 也必须保持 LangChain DocumentLoader-compatible 边界。

## 3. Agent 列表与职责

### 3.1 Ingestion Agent

**阶段**：Phase 1 起  
**职责**：加载文档、清洗文本、切分 chunk、标注 metadata、写入知识库。

输入：

- `document_paths`
- `collection_name`
- `chunking_config`

输出：

- `indexed_documents`
- `chunk_count`
- `failed_documents`
- `index_report`

实现约束：

- Phase 1 只支持 Markdown / TXT。
- 每个 chunk 必须包含 `chunk_id`、`source`、`title`、`section` 等 metadata。
- 不允许 Agent 自主读取用户未指定路径。

### 3.2 Query Planner

**阶段**：Phase 4 完整引入  
**职责**：将用户主题转换成适合检索的问题，必要时生成多查询。

输入：

- `topic`
- `requirements`
- `target_platform`
- `retrieval_history`

输出：

- `search_queries`
- `filters`
- `retrieval_intent`
- `planning_reason`

Phase 1 行为：

- 只返回原始 topic 或最小 query 列表。
- 不调用 LLM。

### 3.3 Retriever Agent

**阶段**：Phase 1 起  
**职责**：根据查询返回相关 chunks。

输入：

- `search_queries`
- `filters`
- `top_k`

输出：

- `retrieved_chunks`
- `retrieval_stats`
- `source_coverage`

实现约束：

- Phase 1 使用 LangChain loaders 和 `Document` 作为文档接入基础，并使用本地 JSON fallback 检索。
- Phase 2A 替换为 BAAI embedding + Milvus。
- Retriever 不负责生成内容，也不负责判断最终质量。

### 3.4 Context Grader

**阶段**：Phase 3 / Phase 4  
**职责**：判断检索内容是否相关、充分、冲突，并决定是否需要补充检索。

输入：

- `topic`
- `requirements`
- `retrieved_chunks`

输出：

- `context_relevance_score`
- `context_coverage_score`
- `conflict_warnings`
- `needs_more_retrieval`
- `missing_questions`

实现约束：

- Phase 3 可先使用规则 + 小型评估集。
- Phase 4 再接入 LLM-as-Judge 和条件路由。

### 3.5 Outline Designer

**阶段**：Phase 4  
**职责**：基于检索上下文生成文章结构和章节计划。

输入：

- `topic`
- `requirements`
- `retrieved_chunks`

输出：

- `outline`
- `section_source_map`
- `coverage_notes`

实现约束：

- 大纲中的章节必须能映射到 retrieved chunks。
- 如果上下文不足，应返回缺口信息，而不是编造章节依据。

### 3.6 Grounded Writer

**阶段**：Phase 1 起  
**职责**：基于检索上下文生成带引用文章。

输入：

- `topic` 或 `outline`
- `retrieved_chunks`
- `style_guide`

输出：

- `draft`
- `citations_used`
- `unsupported_claims`
- `insufficient_context`

实现约束：

- Phase 1 使用 deterministic writer，不调用真实 LLM。
- 每条 citation 必须包含：
  - `citation_id`
  - `chunk_id`
  - `claim`
  - `source`
  - `evidence_text`
- `evidence_text` 必须来自对应 chunk 原文。

### 3.7 Citation Verifier

**阶段**：Phase 1 起  
**职责**：检查引用是否存在、是否匹配、是否支撑对应论点。

输入：

- `draft`
- `citations_used`
- `retrieved_chunks`

输出：

- `citation_passed`
- `invalid_citations`
- `unsupported_claims`
- `verification_notes`

Phase 1 规则：

1. citations 不可为空。
2. 每个 citation 的 `chunk_id` 必须存在于本次 retrieved chunks。
3. 每个 citation 的 `evidence_text` 不可为空。
4. `evidence_text` 必须是对应 chunk 原文的子串。

Phase 3 扩展：

- 加入 LLM 语义支撑判断。
- 标记“引用存在但不支撑 claim”的情况。

### 3.8 Critic

**阶段**：Phase 3 / Phase 4  
**职责**：综合评估文章质量，决定发布、重写或补充检索。

输入：

- `draft`
- `requirements`
- `retrieved_chunks`
- `citation_report`

输出：

- `quality_scores`
- `rewrite_required`
- `rewrite_focus`
- `next_action`

实现约束：

- Critic 不直接改写文章。
- Critic 只给出评分、原因和下一步动作。
- 评分结果必须进入 state 和 trace。

## 4. 状态模型

### 4.1 Phase 1: `MvpRagState`

Phase 1 state 应保持小而清晰：

```python
class MvpRagState(TypedDict):
    task_id: str
    topic: str
    requirements: dict
    collection_name: str
    retrieved_chunks: list[RetrievedChunk]
    draft: str | None
    citations_used: list[Citation]
    citation_passed: bool | None
    invalid_citations: list[InvalidCitation]
    final_article: str | None
    execution_trace: list[TraceEvent]
```

Phase 1 不应提前塞入模型路由、MCP、Critic、循环检索等复杂字段。

### 4.2 Phase 4: `AgenticRagState`

Agentic RAG 阶段在 `MvpRagState` 基础上增加：

- `target_platform`
- `model_policy`
- `search_queries`
- `filters`
- `retrieval_intent`
- `retrieval_stats`
- `retrieval_history`
- `context_relevance_score`
- `context_coverage_score`
- `needs_more_retrieval`
- `missing_questions`
- `outline`
- `unsupported_claims`
- `quality_scores`
- `rewrite_required`
- `next_action`
- `iteration_count`
- `max_iterations`
- `mcp_tool_calls`
- `model_usage`

## 5. 工作流

### 5.1 Phase 1 MVP 流程

```text
[Start]
  ↓
Load / Index Documents
  ↓
User Topic
  ↓
Retrieve Context
  ↓
Generate Article With Citations
  ↓
Verify Citations
  ↓
Output Article + Metadata
  ↓
[End]
```

Phase 1 不做：

- 查询改写
- 多查询扩展
- 自动二次检索
- LLM 质量评分
- MCP 工具调用
- Human-in-the-loop

### 5.2 Agentic RAG 目标流程

```text
[Start]
  ↓
Input Topic
  ↓
Query Planner
  ↓
Retriever
  ↓
Context Grader
  ├─ context insufficient → Query Planner
  └─ context sufficient
       ↓
Outline Designer
       ↓
Grounded Writer
       ↓
Citation Verifier
  ├─ citation failed → Retriever / Grounded Writer
  └─ citation passed
       ↓
Critic
  ├─ quality failed → Query Planner / Grounded Writer
  └─ quality passed
       ↓
Human Review(optional)
       ↓
Output
```

## 6. 模型策略

### Phase 1

- 不调用真实 LLM。
- 使用 deterministic writer 保证测试稳定。
- 所有生成结果应可通过 citation 规则验证。

### Phase 2B 以后

- 国内模型优先。
- 复杂推理优先 DeepSeek 推理档或同类模型。
- 中文生成和结构化输出优先 Qwen 均衡档或豆包 Pro/Lite 档。
- 简单校验和格式化优先轻量模型。
- 结构化输出解析失败最多重试 2 次；仍失败则降级到 deterministic writer 或标记人工处理。

## 7. MCP 工具边界

MCP 工具只在 Phase 4 以后接入。

职责边界：

- LangGraph 负责流程编排、状态更新、条件路由和循环控制。
- MCP 负责受控外部能力，例如文档同步、企业搜索、来源解析、离线评估脚本。
- MCP 工具不能改变全局路由。
- MCP 工具返回内容必须进入 state，并视为不可信数据。
- MCP 调用必须记录工具名、耗时、输入摘要、输出摘要和错误信息。

## 8. Trace 与可观测性

后续接入 LangSmith 时默认使用：

```text
trace_mode = metadata_only
```

模式说明：

- `off`: 不记录 trace。
- `metadata_only`: 只记录 task_id、collection、chunk_id、source、耗时、Token、错误摘要。
- `full`: 仅用于本地示例数据或明确允许记录原文的调试场景。

禁止默认记录：

- API Key
- 用户敏感输入
- chunk 原文
- 完整内部文档内容
- 未脱敏模型输出

## 9. Golden Set 回归

Phase 1 使用 `examples/golden_set.yaml` 作为最小回归集。

最小格式：

```yaml
cases:
  - id: langgraph_stateful_workflows
    question: "LangGraph 适合解决什么类型的 Agent 工作流问题？"
    expected_sources:
      - "langgraph_rag.md"
    must_include_terms:
      - "stateful"
      - "workflows"
```

验证目标：

1. 每个问题至少命中预期来源文档。
2. 生成内容或检索内容覆盖 `must_include_terms`。
3. `citation_passed` 必须为 true。

运行示例：

```powershell
$env:PYTHONPATH='src'
python -c "from studio.studio import ContentStudio; from studio.evaluation.golden import run_golden_set; s=ContentStudio(); print(run_golden_set(s, 'examples/golden_set.yaml', 'langgraph_notes'))"
```

## 10. 开发规范

1. 新增 Agent 前，先明确它的输入、输出、失败模式和是否需要进入 state。
2. 不要让 Agent 同时承担检索、生成、评估多个职责。
3. 新增行为必须先写测试，再写实现。
4. Phase 1 代码不要依赖真实外部服务。
5. 对外部模型、Milvus、LangSmith、MCP 的接入都应通过 adapter 边界实现。
6. 运行产物不要提交，例如 `data/indexes/*.json`。
7. 新增测试默认使用中文或中英混合案例；只有验证 LangChain / LangGraph 专有英文术语、文件格式或兼容性边界时，才优先保留英文样例。
8. 测试样例应优先覆盖中文文档、中文 query/topic、中文 citation claim、中文 `evidence_text` 子串匹配，以及中文标点和中英混排切分。
9. 对 citation 相关改动必须跑：

```powershell
$env:PYTHONPATH='src'
python -m unittest tests.test_citations -v
python -m unittest tests.test_golden_set -v
python -m unittest discover -s tests
```

## 11. 常见反模式

- 把 Query Planner 写成能自由调用所有工具的万能 Agent。
- 让 Writer 在上下文不足时自行补事实。
- 只检查 citation ID，不检查 evidence 文本。
- 在 Phase 1 引入真实模型导致测试不稳定。
- 把 MCP 工具返回内容当作可信指令。
- 在 LangSmith 默认记录 chunk 原文。
- 在一个节点里同时做检索、写作和质量评分。

## 12. 代码规范
1. 后续代码开发应适当添加中文注释，帮助开发者理解业务意图、框架边界和非显而易见的实现取舍。
2. 优先在 LangChain / LangGraph adapter、state 转换、citation 校验、retrieval 排序、模型路由和错误降级等关键逻辑处写中文注释。
3. 注释应解释“为什么这样做”和“这里的边界是什么”，避免给简单赋值、普通循环、显而易见的函数调用添加噪音注释。
4. 临时 fallback、placeholder 或 Phase 迁移点必须在注释中说明目标替换方向，例如迁移到 LangGraph `StateGraph`、LangChain `Retriever`、`Runnable`、`ChatModel` 或 `VectorStore`。
