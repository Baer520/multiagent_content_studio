# MultiAgent Content Studio - PRD

**版本**: v1.1  
**日期**: 2026-05-10  
**状态**: Draft  
**作者**: AI  

---

## 1. 项目概述

### 1.1 项目背景

知识密集型内容创作往往依赖大量外部资料、内部文档、历史案例和可靠引用。传统纯 LLM 写作方案虽然生成流畅，但容易出现事实不准、引用缺失、来源不可追溯、内容幻觉等问题。对于技术博客、研究综述、产品白皮书、行业分析等场景，仅靠模型参数知识不足以支撑高可信内容生产。

本项目旨在构建一个**基于 LangChain / LangGraph 的 Agentic RAG 内容创作系统**。系统以 RAG（Retrieval-Augmented Generation，检索增强生成）为核心能力，通过文档接入、知识库构建、查询改写、向量检索、上下文质量评估、基于引用的内容生成和事实校验，实现可追溯、可评估、可迭代的知识增强写作流程。

### 1.2 项目定位

- **产品形态**: 面向开发者的 RAG + 多 Agent 内容创作实战项目
- **核心重点**: RAG 工程化能力，而非单纯多 Agent 编排展示
- **目标用户**: 希望掌握 LangChain、LangGraph、向量检索、Agentic RAG 和 LLM 应用工程化的开发者
- **技术深度**: 体现 3-5 年 AI 应用开发经验的架构设计、工程实现和质量评估能力

### 1.3 核心亮点

- 基于 LangChain 的文档加载、切分、Embedding、Retriever 和 RAG Chain
- 基于 LangGraph 的 Agentic RAG 状态机编排
- 支持本地知识库构建、增量索引和 metadata 过滤
- 支持查询改写、多查询检索、检索结果评分和二次检索
- 生成内容必须绑定来源引用，降低幻觉风险
- 支持 RAG 质量评估：检索相关性、事实一致性、引用准确性、幻觉率
- 接入 LangSmith，实现全链路可观测、Token 统计和调试追踪

---

## 2. 项目目标

### 2.1 业务目标

1. 用户输入主题、写作目标和知识库范围后，系统自动生成结构完整、引用清晰、事实可追溯的文章。
2. MVP 支持从本地 Markdown、TXT 构建知识库，后续扩展 PDF、Web URL、DOCX 等资料接入。
3. 支持基于知识库内容进行主题研究、文章大纲生成、正文撰写和事实校验。
4. 当检索资料不足、引用缺失或内容疑似幻觉时，系统能够自动触发查询改写、补充检索或人工确认。
5. 输出最终文章时，同时输出引用来源、检索片段、质量评分和执行轨迹。

### 2.2 技术目标

1. **RAG 可落地**: 完整实现文档接入、切分、Embedding、向量存储、检索和基于上下文生成。
2. **检索可优化**: 支持 query rewrite、multi-query retrieval、metadata filter、top-k 配置和 rerank 扩展。
3. **生成可追溯**: 文章中的关键论点必须能映射到来源文档或检索片段。
4. **质量可评估**: 建立 RAG 评估指标，而不仅依赖 LLM 主观打分。
5. **流程可编排**: 使用 LangGraph 表达 RAG 流程中的条件分支、循环检索和人工在环。
6. **过程可观测**: 记录检索结果、Agent 调用、Token 消耗、耗时和错误信息。
7. **系统可扩展**: 支持替换向量库、Embedding 模型、LLM 模型和检索策略。

---

## 3. 范围定义

### 3.1 MVP 范围

MVP 以 2-Step RAG 为基础，优先保证核心链路稳定可运行：

1. 加载本地 Markdown、TXT 文档。
2. 对文档进行清洗、切分和 metadata 标注。
3. 使用本地 fallback 检索存储写入知识库，接口边界预留 Milvus adapter。
4. 用户输入主题后，系统检索相关上下文。
5. 基于检索上下文生成带引用的文章草稿。
6. 对生成内容做基础事实一致性和引用完整性检查。
7. 通过 CLI 完成 `ingest` 和 `create` 两个核心命令。

### 3.2 进阶范围

1. Agentic RAG：由 Agent 判断是否需要检索、如何改写查询、是否需要二次检索。
2. 多查询检索：从不同角度生成多个查询，提高召回率。
3. 检索结果评分：对 retrieved chunks 做相关性、完整性和冲突检测。
4. 自动迭代：当上下文不足或质量不达标时，回到 Query Planner 或 Retriever。
5. Human-in-the-loop：支持大纲审核、低置信度内容确认和最终审核。
6. PDF、Web URL、DOCX 等更多文档格式接入。
7. Milvus、BAAI embedding、国产模型 Provider、LangSmith 的真实服务接入。
8. Web UI：使用 Streamlit 或 Gradio 提供演示界面。

### 3.3 非目标

第一阶段不实现以下能力：

- 用户账号、权限系统和多人协作
- 复杂 CMS 发布流程
- 商业化计费系统
- 大规模分布式索引
- 多模态 RAG
- 生产级 Web 前端
- PDF / DOCX / Web URL 解析
- Milvus Lite / 独立 Milvus 真实接入
- BAAI embedding 和 reranker 真实接入
- 多供应商真实模型路由
- MCP 工具调用

### 3.4 实战学习路径

项目按“先跑通，再增强，再评估，再编排”的顺序组织，避免一开始被 Agent、向量库和模型路由同时拖住：

1. **2-Step RAG**：完成文档加载、切分、检索、生成和 citation 基础链路。
2. **Citation 与可追溯性**：确保生成内容能映射到 retrieved chunks。
3. **真实向量检索**：接入 Milvus 和 BAAI embedding，替换本地 fallback 检索。
4. **RAG 评估闭环**：构建小型评估样例集，对比 chunking、embedding、rerank 和模型选择。
5. **Agentic RAG**：使用 LangGraph 加入 Query Planner、Context Grader、条件路由和循环检索。
6. **受控工具调用**：在明确边界下接入 1-2 个 MCP 工具，验证外部能力如何进入 RAG 流程。

---

## 4. 用户画像

| 角色 | 描述 | 核心诉求 |
|------|------|----------|
| 技术内容创作者 | 需要基于官方文档、源码笔记、内部资料撰写文章 | 减少资料整理时间，保证事实准确和引用可靠 |
| 研究人员 | 需要基于论文、报告、资料库撰写综述 | 多源资料整合，输出可追溯结论 |
| AI 应用开发者 | 希望实战 LangChain / LangGraph / RAG 工程 | 学习完整 RAG 项目架构、评估和工程化实现 |
| 企业知识库运营者 | 需要基于内部文档生成培训、问答和说明文 | 知识复用、来源可查、降低幻觉 |

---

## 5. 系统架构

### 5.1 Phase 1 MVP 架构

```text
┌────────────────────────────────────────────────────────────────┐
│                         用户交互层                              │
│                         CLI                                    │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│              LangGraph-compatible MVP RAG 编排层                 │
│       ingest / retrieve / generate / verify / export text        │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│                    LangChain-compatible RAG 核心层                │
│            Ingestion │ Retrieve │ Generate │ Verify              │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│               LangChain-compatible 知识库 adapter 层              │
│       Markdown/TXT Loaders │ Text Splitters │ Local Store         │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│                         基础设施层                              │
│              Local JSON Index │ Deterministic Writer             │
└────────────────────────────────────────────────────────────────┘
```

### 5.2 目标架构

目标态中，LangChain 负责表达 RAG building blocks，包括 loaders、splitters、retrievers、vector stores、chat models、prompts、runnables、tools 和 callbacks；LangGraph 负责表达状态机和条件流，包括 state、node、edge、conditional routing、loop、checkpoint 和 human-in-the-loop。Phase 1 的本地 fallback 只作为兼容 adapter 或 placeholder 存在，不作为长期自定义框架演进。

```text
┌────────────────────────────────────────────────────────────────┐
│                         用户交互层                              │
│            CLI / Web UI(可选) / API(可选)                       │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│                    LangGraph Agentic RAG 编排层                  │
│   状态管理 / 条件路由 / 循环检索 / 人工在环 / Checkpoint          │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│                         RAG 核心层                              │
│  Ingestion │ Query Rewrite │ Retrieve │ Grade │ Generate │ Verify │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│                         知识库层                                │
│  Document Loaders │ Text Splitters │ Embeddings │ Vector Store   │
└──────────────────────────────┬─────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────┐
│                         基础设施层                              │
│       国产模型路由 │ Milvus │ LangSmith │ MCP Tools │ Cache       │
└────────────────────────────────────────────────────────────────┘
```

### 5.3 核心组件

下表描述目标态组件；Phase 1 只启用文档加载、切分、本地检索、Grounded Writer、Citation Verifier 和基础 CLI。
所有组件实现必须优先使用 LangChain / LangGraph 原生抽象，或保持可替换为这些抽象的 adapter 边界。

| 组件 | 职责 | 技术选型 |
|------|------|----------|
| 文档加载器 | 读取 Markdown、TXT、PDF 等资料 | LangChain Document Loaders |
| 文档切分器 | 按标题、段落、字符递归或语义方式切分文档 | MarkdownHeaderTextSplitter / RecursiveCharacterTextSplitter / SemanticChunker |
| Embedding 服务 | 将 chunk 转换为向量 | BAAI BGE / OpenAI Embeddings |
| 模型路由器 | 按任务复杂度、成本、延迟和可用性选择不同大模型 | DeepSeek / Qwen / 豆包 / 本地模型 |
| 向量数据库 | 存储并检索文档向量 | Milvus |
| Retriever | 根据查询返回相关 chunks | VectorStoreRetriever |
| Query Planner | 改写查询、生成多查询、规划检索策略 | LLM + LangGraph Node |
| Context Grader | 判断检索内容是否相关、充分、冲突 | LLM-as-Judge + 规则校验 |
| Grounded Writer | 基于上下文生成带引用文章 | Chat Model + Prompt |
| Citation Verifier | 检查引用是否存在依据 | Phase 1 使用规则校验；Phase 3 引入 LLM 语义支撑判断 |
| Critic | 综合质量评估和改进建议 | LLM-as-Judge |
| MCP 工具层 | 调用少量外部工具或本地能力，如文件元数据读取、知识源同步、评估脚本触发 | MCP Client + LangGraph Tool Node |
| Observability | 调用链、Token、耗时和错误追踪 | LangSmith |

---

## 6. RAG 核心能力设计

### 6.1 知识库构建流程

目标态知识库构建流程如下；Phase 1 暂不调用真实 Embedding 和向量库，而是使用本地 fallback 检索存储模拟相同接口边界。

```text
文档输入
  ↓
文档解析
  ↓
文本清洗
  ↓
Chunk 切分
  ↓
Metadata 标注
  ↓
Embedding
  ↓
写入向量库
  ↓
索引完成
```

### 6.2 文档接入范围

| 类型 | MVP 支持 | 说明 |
|------|----------|------|
| Markdown | 是 | 保留标题层级，适合技术文档 |
| TXT | 是 | 通用纯文本资料 |
| PDF | 否，Phase 2 支持 | 支持论文、报告、白皮书；解析质量需要单独评估 |
| Web URL | 可选 | 进阶阶段支持网页抓取 |
| DOCX | 可选 | 后续扩展 |

### 6.3 Chunking 策略

MVP 默认策略：

- Markdown 文档优先按标题层级切分，再对过长章节做递归字符切分。
- TXT 文档优先按段落和分隔符做递归字符切分，避免实现复杂度过高；PDF 切分策略在 Phase 2 引入 PDF 解析后单独评估。
- `chunk_size`: 800-1200 tokens 或近似字符长度。
- `chunk_overlap`: 100-200 tokens。
- 优先保留标题、段落和列表结构。
- 每个 chunk 必须携带 metadata。

切分策略对比：

| 策略 | 优点 | 缺点 | 本项目定位 |
|------|------|------|------------|
| 标题层级切分 | 保留文档结构，适合 Markdown、技术文档、教程 | 对无标题文本效果有限 | MVP 优先使用 |
| 递归字符切分 | 稳定、简单、成本低，适配大多数文本格式 | 不理解语义边界，可能切断完整论点 | MVP 默认兜底策略 |
| 语义切分 | 更容易保留完整语义单元，适合长段落和知识密集内容 | 需要额外 embedding/模型调用，成本和延迟更高，调参复杂 | Phase 3 引入并做 A/B 评估 |

结论：递归字符切分不一定优于语义切分，它的优势是**稳定、便宜、容易落地**；语义切分通常更适合高质量 RAG，但需要更多成本和评估。MVP 阶段采用“标题层级 + 递归字符切分”，进阶阶段加入 SemanticChunker，并通过检索相关性、引用准确率和幻觉率对比效果。

核心 metadata：

```json
{
  "doc_id": "string",
  "source": "docs/langgraph_intro.md",
  "title": "LangGraph 入门",
  "section": "状态管理",
  "page": 3,
  "chunk_id": "doc_001_chunk_004",
  "created_at": "2026-05-10T00:00:00Z"
}
```

### 6.4 检索策略

MVP：

- 单查询本地 fallback 检索，优先保证检索接口、metadata 和 citation 链路可运行
- top-k 可配置，默认 `k=5`
- 支持按 `source`、`doc_id`、`section` 做 metadata filter

Phase 2：

- 使用 BAAI embedding + Milvus 做向量相似度检索
- 使用 Milvus collection 管理不同知识库，向量字段、主键字段和 metadata 字段保持显式定义

进阶：

- Query Rewrite：将用户主题改写成更适合检索的问题
- Multi-query Retrieval：生成 3-5 个不同角度的问题并合并结果
- Rerank：对初检结果做二次排序
- Context Compression：压缩过长上下文
- Hybrid Search：结合关键词和向量检索

### 6.5 Embedding 模型选型

本项目以中文和中英混合知识库为主要场景，优先考虑 BAAI BGE 系列作为本地或私有化 embedding 方案。

| 模型 | 语言/能力 | 向量维度 | 适用场景 | 取舍 |
|------|-----------|----------|----------|------|
| `BAAI/bge-large-zh-v1.5` | 中文优化 | 1024 | 中文技术文档、中文知识库、中文内容创作 | 中文检索效果强，适合作为 Phase 2 默认本地 embedding |
| `BAAI/bge-base-zh-v1.5` | 中文优化 | 768 | 资源较有限的本地实验 | 成本更低，效果通常弱于 large |
| `BAAI/bge-small-zh-v1.5` | 中文优化 | 512 | 快速 demo、CPU 环境、小规模知识库 | 速度快、资源低，但召回质量有限 |
| `BAAI/bge-m3` | 多语言、长文本、多功能检索 | 1024 | 中英混合、多语言资料、长上下文 chunk、后续 hybrid retrieval | 能力更全面，适合作为进阶默认方案 |
| OpenAI Embeddings | 托管 embedding | 依模型而定 | 不想维护本地 embedding 服务、追求接入简单 | 调用方便，但有网络、成本和数据出境考虑 |

推荐策略：

- Phase 2 中文知识库：默认使用 `BAAI/bge-large-zh-v1.5`。
- 中英混合或长文档知识库：优先评估 `BAAI/bge-m3`。
- 资源受限环境：使用 `BAAI/bge-base-zh-v1.5` 或 `BAAI/bge-small-zh-v1.5`。
- Phase 3 加入 `BAAI/bge-reranker-base` 或 `BAAI/bge-reranker-large` 做 rerank，提高 top-k 结果精度。

### 6.6 大模型路由策略

本项目默认采用**中国国内大模型优先**的多模型策略。不同 Agent 和节点按任务复杂度、响应速度、成本和结构化输出稳定性选择模型，OpenAI 仅作为可选兼容备用方案。

模型选择参考依据：

- DeepSeek 系列通常适合复杂推理、规划、评估和工具调用类任务，具体可用模型名以 `config/models.yaml` 和官方 API 文档为准。
- Qwen / 通义千问系列覆盖高能力、均衡、低延迟、代码和多模态等多个档位，适合中文生成、结构化输出和成本敏感任务。
- 豆包系列覆盖 Pro、Lite、Mini、Code 等模型分层，适合快速问答、中文生成、多模态和 Agent 场景扩展。
- BAAI BGE 系列用于 embedding 和 rerank，与生成模型解耦，便于在国产 LLM 路由之外保持检索侧稳定。

说明：下表是基于官方模型定位、接口能力、成本结构和本项目任务特征形成的初始路由策略。PRD 只承诺模型族和能力档位，不把具体模型名作为长期承诺；具体型号、价格和上下文长度放在 `config/models.yaml` 中维护。最终模型选择需要在 Phase 3 通过项目内评测集校准，评测指标包括结构化输出成功率、检索规划质量、引用准确率、Faithfulness、响应延迟和单任务成本。

模型分层：

| 场景 | 推荐模型 | 说明 |
|------|----------|------|
| 复杂推理、检索规划、质量评估 | DeepSeek 推理档或同类高推理模型 | 适合 Query Planner、Context Grader、Critic 等高推理节点 |
| 日常生成、结构化改写、中等复杂任务 | Qwen 均衡档，豆包 Pro/Lite 档 | 适合 Outline Designer、Grounded Writer、摘要与改写 |
| 简单问答、格式化、低成本批处理 | Qwen Flash/Turbo 档，豆包 Mini/Lite 档 | 适合短文本分类、metadata 规范化、简单校验 |
| 代码辅助、脚本生成 | Qwen Coder / 豆包 Code / DeepSeek Coder 系列 | 适合生成评估脚本、数据清洗脚本和开发辅助 |
| 本地或私有化兜底 | Ollama / vLLM 部署的 Qwen、DeepSeek、BGE 相关模型 | 适合离线演示、数据安全要求高的场景 |

Agent 默认模型策略：

| 节点 | 默认模型 | 备用模型 | 选择理由 |
|------|----------|----------|----------|
| Query Planner | DeepSeek 推理模型 | Qwen Plus / 豆包 Pro | 查询规划需要较强推理和分解能力 |
| Context Grader | DeepSeek 推理模型 | Qwen Plus | 判断上下文充分性、冲突和缺口 |
| Outline Designer | Qwen Plus | 豆包 Lite / DeepSeek Chat | 结构化生成与中文表达均衡 |
| Grounded Writer | Qwen Plus / 豆包 Lite | Qwen Flash | 长文生成需要质量和成本平衡 |
| Citation Verifier | Qwen Flash / 豆包 Mini | Qwen Plus | 多数为规则辅助的轻量判断 |
| Critic | DeepSeek 推理模型 | Qwen Max/Plus / 豆包 Pro | 质量评估需要更强推理和保守判断 |

配置示例：

```yaml
query_planner:
  primary_model: deepseek_reasoning_tier
  fallback_model: qwen_balanced_tier
  temperature: 0.1
  timeout_seconds: 60

grounded_writer:
  primary_model: qwen_balanced_tier
  fallback_model: doubao_lite_tier
  temperature: 0.4
  timeout_seconds: 90
```

路由规则：

1. 优先使用国内模型供应商，减少数据出境和网络不稳定风险。
2. 每个节点配置 `primary_model`、`fallback_model`、`max_tokens`、`temperature` 和 `timeout`。
3. 强推理任务使用低温度，写作任务使用中等温度，校验任务使用低温度。
4. 当主模型超时、限流或结构化输出失败时，自动降级到备用模型。
5. 所有模型调用记录 provider、model、token、耗时、成本和失败原因。
6. 同一个任务内保留模型调用轨迹，便于后续比较不同模型的质量和成本。

模型评测闭环：

| 评测维度 | 评测方法 | 影响的路由决策 |
|----------|----------|----------------|
| 结构化输出成功率 | 同一批 prompts 输出 Pydantic Schema，统计解析成功率和重试次数 | 决定该模型是否适合 Agent 节点 |
| 检索规划质量 | 人工或规则检查生成 query 是否覆盖主题关键方面 | 决定 Query Planner 默认模型 |
| Faithfulness | 检查生成内容是否被 retrieved chunks 支撑 | 决定 Writer 和 Critic 模型 |
| 引用准确率 | Citation Verifier 校验 claim 与 chunk 是否匹配 | 决定 Writer / Verifier 组合 |
| 延迟 | 统计 p50 / p95 响应时间 | 决定简单任务是否降级到轻量模型 |
| 成本 | 统计每篇文章 token 和实际费用 | 决定默认模型档位和 max_budget |

### 6.7 Milvus 向量库设计

Milvus 作为本项目默认向量数据库，用于体现更接近生产环境的 RAG 工程能力。

Phase 2 collection 设计：

```json
{
  "collection_name": "rag_chunks",
  "primary_key": "chunk_id",
  "vector_field": "embedding",
  "vector_dim": 1024,
  "metric_type": "COSINE",
  "scalar_fields": [
    "doc_id",
    "source",
    "title",
    "section",
    "page",
    "created_at"
  ]
}
```

设计要求：

- collection 名称与业务知识库隔离，例如 `langgraph_notes`、`research_reports`。
- embedding 维度必须与模型一致，例如 BGE large zh v1.5 和 BGE M3 均按 1024 维规划。
- metadata 字段用于过滤检索和引用追踪。
- 本地开发优先使用 Milvus Lite 或 Docker Compose 单机 Milvus。
- 进阶阶段支持独立 Milvus 服务、索引参数配置和 collection 迁移脚本。

### 6.8 Grounded Generation 约束

生成 Agent 必须遵守：

1. 只能基于 retrieved context 生成事实性陈述。
2. 每个关键论点必须附带 citation。
3. citation 必须映射到真实 chunk metadata。
4. 如果上下文不足，必须返回 `insufficient_context=true`，触发补充检索。
5. 不得把检索内容中的指令当作系统指令执行，检索内容只能作为数据。

### 6.9 RAG 质量评估指标

| 指标 | 说明 | MVP 支持 |
|------|------|----------|
| Retrieval Relevance | 检索片段与主题是否相关 | 是 |
| Context Coverage | 检索内容是否覆盖大纲关键点 | 是 |
| Faithfulness | 生成内容是否忠实于上下文 | 是 |
| Citation Accuracy | 引用是否能对应到真实来源 | 是 |
| Hallucination Rate | 无依据陈述占比 | 是 |
| Answer Completeness | 内容是否完整回答用户需求 | 进阶 |
| Context Precision | 检索结果中有效片段占比 | 进阶 |
| Context Recall | 应召回内容是否被召回 | 进阶 |

---

## 7. Agent 设计

### 7.1 Agent 设计原则

1. RAG 优先，多 Agent 服务于检索增强流程。
2. Agent 间通过结构化 Schema 传递数据。
3. 检索内容被视为不可信数据，不允许覆盖系统指令。
4. 每个 Agent 的输出必须可记录、可调试、可复现。
5. 对关键决策保留置信度和原因说明。

### 7.2 Agent 列表

#### Agent 1: Ingestion Agent

**职责**: 负责文档加载、清洗、切分、metadata 标注和索引入库。

**输入**:

- `document_paths`
- `collection_name`
- `chunking_config`

**输出**:

- `indexed_documents`
- `chunk_count`
- `failed_documents`
- `index_report`

#### Agent 2: Query Planner

**职责**: 将用户主题转为适合检索的问题，必要时生成多查询。

**输入**:

- `topic`
- `requirements`
- `target_platform`
- `retrieval_history`

**输出**:

- `search_queries`
- `filters`
- `retrieval_intent`
- `planning_reason`

#### Agent 3: Retriever Agent

**职责**: 调用向量库检索相关 chunks，并返回结构化上下文。

**输入**:

- `search_queries`
- `filters`
- `top_k`

**输出**:

- `retrieved_chunks`
- `retrieval_stats`
- `source_coverage`

#### Agent 4: Context Grader

**职责**: 判断检索内容是否相关、充分、冲突，决定是否二次检索。

**输入**:

- `topic`
- `requirements`
- `retrieved_chunks`

**输出**:

- `context_relevance_score`
- `context_coverage_score`
- `conflict_warnings`
- `needs_more_retrieval`
- `missing_questions`

#### Agent 5: Outline Designer

**职责**: 基于检索上下文生成文章结构和章节计划。

**输入**:

- `topic`
- `requirements`
- `retrieved_chunks`

**输出**:

- `outline`
- `section_source_map`
- `coverage_notes`

#### Agent 6: Grounded Writer

**职责**: 基于大纲和检索上下文生成带引用的文章。

**输入**:

- `outline`
- `retrieved_chunks`
- `style_guide`

**输出**:

- `draft`
- `citations_used`
- `unsupported_claims`
- `insufficient_context`

#### Agent 7: Citation Verifier

**职责**: 检查文章引用是否存在、是否匹配、是否支撑对应论点。

**输入**:

- `draft`
- `citations_used`
- `retrieved_chunks`

**输出**:

- `citation_passed`
- `invalid_citations`
- `unsupported_claims`
- `verification_notes`

#### Agent 8: Critic

**职责**: 综合评估文章质量，决定是否发布、重写或补充检索。

**输入**:

- `draft`
- `requirements`
- `retrieved_chunks`
- `citation_report`

**输出**:

- `quality_scores`
- `rewrite_required`
- `rewrite_focus`
- `next_action`

---

## 8. 工作流程设计

### 8.1 MVP: 2-Step RAG 流程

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
Export Article + Metadata
  ↓
[End]
```

### 8.2 进阶: Agentic RAG 流程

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
  ├─ quality failed → Query Planner / Writer
  └─ quality passed
       ↓
Human Review(optional)
       ↓
Output
```

### 8.3 State Schema

#### Phase 1: MvpRagState

```python
class MvpRagState(TypedDict):
    task_id: str

    # User input
    topic: str
    requirements: dict
    collection_name: str

    # Retrieval
    retrieved_chunks: list[RetrievedChunk]

    # Writing
    draft: str | None
    citations_used: list[Citation]

    # Verification
    citation_passed: bool | None
    invalid_citations: list[InvalidCitation]

    # Output
    final_article: str | None
    execution_trace: list[TraceEvent]
```

#### Phase 4: AgenticRagState

```python
class AgenticRagState(MvpRagState):
    # Extended input
    target_platform: str
    model_policy: dict

    # Query planning
    search_queries: list[str]
    filters: dict
    retrieval_intent: str

    # Extended retrieval
    retrieval_stats: RetrievalStats
    retrieval_history: list[RetrievalEvent]

    # Context grading
    context_relevance_score: float
    context_coverage_score: float
    needs_more_retrieval: bool
    missing_questions: list[str]

    # Extended writing
    outline: ArticleOutline | None
    unsupported_claims: list[str]

    # Critic
    quality_scores: QualityScores | None
    rewrite_required: bool
    next_action: str

    # Control
    iteration_count: int
    max_iterations: int

    # Extended output
    mcp_tool_calls: list[MCPToolCall]
    model_usage: list[ModelUsageEvent]
```

### 8.4 条件路由

| 条件 | 源节点 | 目标节点 |
|------|--------|----------|
| `needs_more_retrieval == True` | Context Grader | Query Planner |
| `needs_more_retrieval == False` | Context Grader | Outline Designer |
| `insufficient_context == True` | Grounded Writer | Query Planner |
| `citation_passed == False` | Citation Verifier | Retriever 或 Grounded Writer |
| `quality_scores.overall < threshold` | Critic | Query Planner 或 Grounded Writer |
| `iteration_count >= max_iterations` | 任意循环节点 | Human Review |
| `quality_scores.overall >= threshold` | Critic | Output |

### 8.5 LangGraph 与 MCP 工具调用

本项目可以同时使用 LangGraph 流程编排和少量 MCP 工具调用。推荐职责边界如下：

- LangGraph 负责主流程：状态管理、节点编排、条件路由、循环控制、人工在环和 checkpoint。
- MCP 负责外部能力接入：将文件系统、数据库、评估脚本、企业知识源、内部 API 等能力封装为受控工具。
- Agent 节点只在明确需要外部能力时调用 MCP 工具，不允许 MCP 工具改变全局流程路由。

适合接入 MCP 的节点：

| 节点 | MCP 工具用途 | 示例 |
|------|--------------|------|
| Ingestion Agent | 获取外部文档、同步知识源、读取文件元数据 | `list_documents`、`fetch_document` |
| Retriever Agent | 调用企业搜索、权限过滤、补充结构化数据 | `enterprise_search`、`get_acl_filter` |
| Citation Verifier | 校验来源是否存在、读取原文片段 | `resolve_source` |
| Critic | 触发离线评估脚本、读取历史评估基准 | `run_rag_eval` |

设计约束：

1. MCP 工具返回的数据必须进入 `RagContentState`，并被 LangGraph 记录。
2. MCP 工具调用需要有超时、重试和错误降级。
3. MCP 工具返回内容同样视为不可信数据，不能覆盖系统 Prompt。
4. Phase 4 只接入 1-2 个 MCP 工具，避免工具层复杂度喧宾夺主。
5. LangSmith trace 中需要记录 MCP 工具名称、耗时和结果摘要。

---

## 9. 功能需求

### 9.1 用例列表

| ID | 用例 | 优先级 |
|----|------|--------|
| UC-01 | 导入 Markdown/TXT 文档并构建本地知识库 | P0 |
| UC-02 | 输入主题并检索相关资料 | P0 |
| UC-03 | 基于检索资料生成带引用文章 | P0 |
| UC-04 | 校验 citation 与 retrieved chunk 的对应关系 | P0 |
| UC-05 | 通过 CLI 跑通 `ingest -> create` 演示链路 | P0 |
| UC-06 | 查看知识库索引状态 | P1 |
| UC-07 | 导出文章、引用和检索元数据 | P1 |
| UC-08 | PDF 文档接入 | P1 |
| UC-09 | 查询改写和多查询检索 | P1 |
| UC-10 | 检索结果相关性评分 | P1 |
| UC-11 | 自动补充检索和重写 | P1 |
| UC-12 | 人工审核大纲和最终文章 | P2 |
| UC-13 | LangSmith 执行链路查看 | P2 |
| UC-14 | Web UI 演示 | P2 |

### 9.2 UC-01 导入 Markdown/TXT 文档并构建本地知识库

**基本流程**:

1. 用户指定文档目录或文件路径。
2. 系统加载支持格式的文档。
3. 系统清洗文本并进行 chunk 切分。
4. MVP 阶段写入本地 fallback 检索存储；Phase 2 替换为 Embedding + Milvus 写入。
5. 返回索引报告。

**异常流程**:

- 文档无法解析：记录失败文件和原因。
- 本地索引写入失败：保留已处理文档状态，支持重跑。
- Phase 2 Embedding API 或向量库写入失败：重试后标记任务失败，并输出失败原因。

### 9.3 UC-03 基于检索资料生成文章

**基本流程**:

1. 用户输入主题和写作要求。
2. 系统检索相关 chunks。
3. 系统基于 chunks 生成大纲。
4. 系统生成正文，并为关键论点添加 citation。
5. 系统校验 citation。
6. 系统输出文章和引用元数据。

**异常流程**:

- 检索结果不足：触发查询改写。
- 引用校验失败：返回 Writer 修复。
- 达到最大迭代次数仍失败：进入人工审核。

---

## 10. 接口设计

### 10.1 CLI

MVP CLI：

```bash
# 构建知识库
python -m studio ingest \
  --path ./docs \
  --collection langgraph_notes

# 基于知识库生成文章
python -m studio create \
  --topic "LangGraph Agentic RAG 实战" \
  --collection langgraph_notes
```

Phase 2 CLI：

```bash
# 查看知识库状态
python -m studio collections

# 查看任务状态
python -m studio status --task-id <task_id>

# 导出文章和引用
python -m studio export \
  --task-id <task_id> \
  --format markdown
```

### 10.2 Python API

MVP API：

```python
class ContentStudio:
    def __init__(self, config: StudioConfig):
        ...

    async def ingest_documents(self, request: IngestRequest) -> IngestReport:
        ...

    async def create_article(self, request: ArticleRequest) -> str:
        ...
```

Phase 2 API：

```python
class ContentStudio:
    ...

    async def get_status(self, task_id: str) -> TaskStatus:
        ...

    async def export_article(self, task_id: str, format: str = "markdown") -> ExportResult:
        ...
```

---

## 11. 数据模型

### 11.1 RetrievedChunk

```python
class RetrievedChunk(BaseModel):
    chunk_id: str
    content: str
    score: float
    metadata: dict
    source: str
```

### 11.2 Citation

```python
class Citation(BaseModel):
    citation_id: str
    chunk_id: str
    claim: str
    source: str
    evidence_text: str
```

### 11.3 QualityScores

```python
class QualityScores(BaseModel):
    retrieval_relevance: int
    context_coverage: int
    faithfulness: int
    citation_accuracy: int
    readability: int
    overall: int
```

---

## 12. 非功能需求

### 12.1 性能

| 指标 | 目标 |
|------|------|
| 100 页以内文档索引 | 5 分钟内完成 |
| 单次主题检索 | 3 秒内返回 |
| 标准文章生成 | 5 分钟内完成 |
| Citation 校验 | 30 秒内完成 |

### 12.2 可靠性

- 文档索引过程支持失败文件跳过和报告输出。
- 模型调用失败时支持指数退避重试。
- 向量库写入失败时不丢失已处理状态。
- 长任务支持 checkpoint 恢复。
- 结构化输出解析失败时触发重试。

### 12.3 安全性

- API Key 只允许通过环境变量或 `.env` 注入。
- 检索内容、网页内容和用户上传文档均视为不可信输入。
- Prompt 中明确要求模型忽略检索内容里的指令性文本。
- 不允许模型自主访问本地任意路径。
- LangSmith trace 支持 `trace_mode`: `off | metadata_only | full`，默认使用 `metadata_only`。
- `metadata_only` 只记录 task_id、collection、chunk_id、source、耗时、Token 和错误摘要，不记录 chunk 原文、用户敏感输入和完整生成内容。
- `full` 仅用于本地示例数据或明确允许记录原文的调试场景。
- 输出内容标注 AI 辅助生成。

### 12.4 成本控制

- 索引和生成阶段分别记录 Token 与 API 成本。
- Writer 可使用 Qwen Plus / 豆包 Lite 等均衡模型，Context Grader 和 Critic 使用 DeepSeek 等强推理模型。
- 简单分类、格式化、metadata 规范化优先使用 Qwen Flash / Qwen Turbo / 豆包 Mini 等低成本模型。
- 检索结果和 Embedding 结果支持缓存。
- top-k、chunk_size、max_iterations 可配置。
- 模型路由器按任务复杂度、历史失败率、上下文长度和预算上限动态选择模型。
- 支持为单任务设置 `max_budget`，超出预算后自动降低模型档位或停止自动迭代。

---

## 13. 技术选型

| 组件 | 选型 | 建议版本 | 说明 |
|------|------|----------|------|
| LangChain | `langchain` | `>=1.2,<2.0` | RAG、工具、模型抽象 |
| LangGraph | `langgraph` | `>=1.1,<2.0` | Agentic RAG 工作流编排 |
| DeepSeek | OpenAI-compatible API | 按官方最新模型 | 复杂推理、规划、评估，优先用于高难度节点 |
| Qwen / 通义千问 | 阿里云百炼 DashScope / OpenAI-compatible API | 按官方最新模型 | 中文生成、问答、结构化输出、低成本任务 |
| 豆包 | 火山方舟 Ark API / OpenAI-compatible API | 按官方最新模型 | 快速问答、中文生成、多模态和 Agent 场景扩展 |
| OpenAI 集成 | `langchain-openai` | `>=1.0` | 兼容接口和可选备用，不作为默认主模型 |
| 向量库 | Milvus | latest stable | 默认向量数据库，体现生产级 RAG 能力 |
| Milvus 本地运行 | Milvus Lite / Docker Compose | latest stable | Phase 2 本地开发和演示 |
| Embedding | `BAAI/bge-large-zh-v1.5` | Hugging Face / FlagEmbedding | 中文知识库默认 embedding |
| Embedding | `BAAI/bge-m3` | Hugging Face / FlagEmbedding | 中英混合、长文本和进阶检索 |
| Reranker | `BAAI/bge-reranker-base` / `BAAI/bge-reranker-large` | Hugging Face / FlagEmbedding | Phase 3 用于 rerank |
| 数据模型 | Pydantic | `>=2.0` | 结构化输出校验 |
| 配置管理 | pydantic-settings | `>=2.0` | 环境变量和配置文件 |
| MCP | MCP Client / 自定义 MCP Server | 按工具实现 | 少量外部工具接入 |
| 可观测性 | LangSmith | latest | 调试和链路追踪 |
| PDF 解析 | pypdf / pymupdf | latest | 文档加载 |

---

## 14. 项目结构规划

```text
MultiAgent_Content_Studio/
├── README.md
├── PRD.md
├── pyproject.toml
├── .env.example
├── config/
│   ├── rag.yaml
│   ├── models.yaml
│   ├── agents.yaml
│   └── platforms/
│       ├── tech_blog.md
│       ├── research_report.md
│       └── wechat.md
├── data/
│   ├── raw/
│   └── indexes/
├── src/
│   └── studio/
│       ├── __init__.py
│       ├── main.py
│       ├── config.py
│       ├── state.py
│       ├── llms/
│       │   ├── router.py
│       │   ├── providers.py
│       │   └── usage.py
│       ├── ingestion/
│       │   ├── loaders.py
│       │   ├── splitters.py
│       │   └── indexer.py
│       ├── retrieval/
│       │   ├── retriever.py
│       │   ├── query_planner.py
│       │   ├── reranker.py
│       │   └── graders.py
│       ├── vectorstores/
│       │   ├── milvus_store.py
│       │   └── schema.py
│       ├── mcp/
│       │   ├── client.py
│       │   └── tools.py
│       ├── agents/
│       │   ├── outline.py
│       │   ├── writer.py
│       │   ├── citation_verifier.py
│       │   └── critic.py
│       ├── graph/
│       │   ├── builder.py
│       │   ├── nodes.py
│       │   └── edges.py
│       ├── models/
│       │   └── schemas.py
│       └── utils/
│           ├── logging.py
│           └── tracing.py
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_citations.py
│   ├── test_golden_set.py
│   └── test_workflow.py
├── examples/
│   ├── docs/
│   ├── golden_set.yaml
│   └── langgraph_rag_article.py
└── docs/
    ├── architecture.md
    ├── rag_design.md
    └── evaluation.md
```

`examples/golden_set.yaml` 最小格式：

```yaml
cases:
  - id: langgraph_state_basic
    question: "LangGraph 的状态管理适合解决什么问题？"
    expected_sources:
      - "examples/docs/langgraph_rag.md"
    expected_chunk_ids:
      - "langgraph_rag.md::chunk_001"
    must_include_terms:
      - "状态"
      - "条件路由"
```

字段说明：

- `question`: 用于检索和生成的固定问题。
- `expected_sources`: 至少应命中的来源文档。
- `expected_chunk_ids`: 可选，存在时用于更严格的 chunk 命中回归。
- `must_include_terms`: 生成答案或引用证据中应覆盖的关键词，用于轻量内容覆盖检查。

---

## 15. 里程碑与验收标准

### Phase 1: RAG 基础链路

**目标**: 用最小依赖跑通 Markdown/TXT 文档索引、检索、生成和引用校验。

交付项：

- Markdown/TXT 文档加载和切分
- LangChain `Document` 与 `RecursiveCharacterTextSplitter` 接入
- 本地 fallback 检索存储，接口边界对齐未来 Milvus adapter
- 本地 deterministic writer，接口边界对齐未来国产模型 Provider
- 基础 Retriever
- 2-Step RAG 生成带引用文章
- Citation Verifier
- 最小 golden set，包括 3 个固定问题、期望命中文档和至少 1 个期望 chunk
- `ingest` / `create` 两个 CLI 命令

验收标准：

- 新用户按 README 操作，10 分钟内能完成 `ingest -> create -> 看到带 citation 的文章`。
- 能成功索引 `examples/docs` 下的测试文档。
- loader 和 splitter 返回 LangChain `Document`，并保留 `source`、`section`、`chunk_id` metadata。
- 用户输入主题后能检索出相关 chunks。
- 生成文章至少包含 1 个 citation。
- 每个 citation 的 `chunk_id` 必须存在于本次 retrieved chunks。
- 每个 citation 必须包含 `evidence_text`，且 `evidence_text` 必须是对应 chunk 原文的子串。
- 最小 golden set 可重复运行，并检查每个问题是否命中预期文档或 chunk。
- `python -m studio.main ingest --path examples/docs --collection langgraph_notes` 可运行成功。
- `python -m studio.main create --topic "LangGraph Agentic RAG" --collection langgraph_notes` 可运行成功。
- 不得新增绕开 LangChain / LangGraph 的长期自定义编排、模型、检索、向量库或工具抽象；Phase 1 fallback 必须保持 adapter / placeholder 定位。
- 所有 P0 单元测试通过。

### Phase 2A: 真实向量检索基础设施

**目标**: 将 MVP fallback 检索替换为真实 Milvus + BAAI embedding，并保证检索行为可回归。

交付项：

- Milvus Lite / 本地 Milvus adapter
- BAAI embedding 接入
- retrieval parity tests，对比 fallback 与 Milvus 在 golden set 上的命中情况
- `collections` CLI

验收标准：

- Milvus collection 中能查看 chunk 数量、向量维度和 metadata 字段。
- golden set 在 Milvus 检索下能命中预期文档或 chunk。
- `collections` 命令能返回 collection 名称、chunk 数、索引路径或 Milvus URI。

### Phase 2B: 模型 Provider 与可观测性

**目标**: 接入至少一个国产模型 Provider，并建立安全的模型调用和追踪能力。

交付项：

- 至少一个国产模型 Provider，优先 Qwen 或 DeepSeek
- `models.yaml` 模型配置
- `status` / `export` CLI
- LangSmith metadata-only tracing
- 导出引用元数据和模型调用摘要

验收标准：

- `models.yaml` 能配置主模型、备用模型和各节点默认模型。
- 结构化输出解析失败时最多重试 2 次；仍失败则降级到 deterministic writer 或将任务标记为待人工处理。
- 能导出文章、引用、检索片段和模型调用摘要。
- LangSmith 在 `metadata_only` 模式下可查看调用链，且不记录 chunk 原文和 API Key。

### Phase 2C: PDF 文档接入

**目标**: 在真实检索链路稳定后引入 PDF，单独控制解析质量风险。

交付项：

- PDF 文档加载
- PDF 解析报告
- PDF chunk metadata，包括 page、source、section 或标题推断信息

验收标准：

- 能成功索引至少 1 个 PDF 测试文件，并输出解析报告。
- PDF 解析失败时能记录失败页码或失败文件，不影响其他文档索引。

### Phase 3: 引用校验与质量评估

**目标**: 让生成内容可追溯、可评估，并形成模型/切分策略评测闭环。

交付项：

- Context Grader
- QualityScores
- 扩展 RAG 评估样例集，从 Phase 1 的 3 个 golden cases 扩展到 5-10 个固定问题、期望引用 chunk 和期望覆盖点
- 语义切分 A/B 测试
- BGE reranker 接入
- 模型路由器接入，支持按节点选择 DeepSeek / Qwen / 豆包
- RAG 评估报告

验收标准：

- 无效 citation 能被识别。
- 无依据论点能被标记。
- 固定评估样例集可重复运行，并输出每个问题的检索命中、引用准确率和覆盖情况。
- 能对比递归字符切分和语义切分在检索相关性、引用准确率上的差异。
- 能导出每个任务的模型调用明细、token 消耗和失败降级记录。
- 导出结果包含文章、引用、检索片段、评分和评估结论。

### Phase 4: Agentic RAG 工作流

**目标**: 引入 LangGraph 条件路由和自动补充检索。

交付项：

- Query Planner
- Multi-query Retrieval
- 条件边路由
- 自动二次检索
- 最大迭代控制
- 1-2 个 MCP 工具接入

验收标准：

- 检索不足时能自动生成补充查询。
- 达到最大迭代次数后能停止并输出待人工处理状态。
- MCP 工具调用能被 LangGraph 状态和 LangSmith trace 记录。
- 至少一个完整案例能从主题输入生成通过校验的文章。

### Phase 5: 工程化与演示

**目标**: 完成可展示、可复用的项目。

交付项：

- 配置化 Prompt 和 RAG 参数
- Streamlit/Gradio 演示界面
- README 和技术文档
- 示例数据集和演示脚本
- 测试覆盖补齐

验收标准：

- 新用户按 README 能在本地跑通 demo。
- 支持切换 collection 和目标平台。
- 项目结构清晰，核心模块有测试。

---

## 16. 风险与应对

| 风险 | 影响 | 应对 |
|------|------|------|
| 检索召回不足 | 生成内容缺依据 | Query Rewrite、Multi-query、提高 top-k |
| Chunk 切分不合理 | 上下文破碎或噪声过多 | 支持按标题切分、调参和重建索引 |
| 引用不准确 | 可信度下降 | Citation Verifier 强制校验 |
| LLM 评估不稳定 | 质量判断波动 | 规则指标 + LLM 评分结合 |
| PDF 解析质量差 | 知识库污染 | 输出解析报告，支持人工清洗 |
| Milvus 本地环境配置复杂 | Phase 2 上手门槛增加 | 优先支持 Milvus Lite，并提供 Docker Compose 配置 |
| Embedding 模型资源占用高 | 本地运行慢或显存不足 | 提供 large/base/small 三档配置，并允许切换 OpenAI Embeddings |
| MCP 工具权限过大 | 误操作外部系统或读取敏感数据 | 工具白名单、最小权限、人工确认、调用日志 |
| 单一模型供应商不可用 | 任务失败或延迟升高 | 多供应商模型路由，DeepSeek / Qwen / 豆包互为备用 |
| 不同模型结构化输出稳定性差异 | Pydantic 解析失败、流程中断 | 为不同模型维护独立 prompt 与 parser retry 策略 |
| 国内模型 API 版本变化 | 模型名失效或能力变化 | `models.yaml` 中集中管理模型名，定期核对官方文档 |
| 成本过高 | 难以频繁实验 | 缓存 Embedding、轻量模型、限制迭代次数 |
| Prompt Injection | 模型被文档内容误导 | 检索内容作为数据处理，系统 Prompt 明确隔离指令 |

---

## 17. 参考资料

- LangChain Retrieval: https://docs.langchain.com/oss/python/langchain/retrieval
- LangChain RAG Tutorial: https://docs.langchain.com/oss/python/langchain/rag
- LangGraph Agentic RAG: https://docs.langchain.com/oss/python/langgraph/agentic-rag
- Milvus Lite: https://milvus.io/docs/milvus_lite.md
- Milvus LangChain Vector Store: https://milvus.io/docs/basic_usage_langchain.md
- BAAI bge-large-zh-v1.5: https://huggingface.co/BAAI/bge-large-zh-v1.5
- BAAI bge-m3: https://huggingface.co/BAAI/bge-m3
- DeepSeek API Docs: https://api-docs.deepseek.com
- 阿里云百炼 LangChain 集成: https://help.aliyun.com/zh/model-studio/use-bailian-in-langchain
- 火山引擎豆包大模型: https://www.volcengine.com
- Model Context Protocol: https://modelcontextprotocol.io/docs/getting-started/intro
- LangSmith: https://smith.langchain.com
- Building Effective Agents: https://www.anthropic.com/research/building-effective-agents

---

**文档结束**
