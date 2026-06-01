# Real Service Acceptance Guide

This guide is the Phase 5 handoff checklist for local demo and real-service validation. Commands assume Windows PowerShell from the repository root.

## 1. Local Deterministic Demo

Run this first when you only want to prove the app wiring works without Milvus, real model calls, MCP servers, or LangSmith:

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m studio.main demo --path examples/docs --golden-set examples/golden_set.yaml --collection demo_notes --topic "LangGraph Agentic RAG"
```

Expected result:

- JSON includes `collection_name`, `topic`, `task_id`, `ingest`, `status`, `exports`, and `evaluation`.
- `status.status` is `succeeded`.
- `exports.markdown` and `exports.json` are `available`.
- The response is metadata-only and does not include retrieved chunk text, prompts, API keys, or the full generated article.

## 2. Milvus + BGE Smoke

Set `.env` for a running Milvus service and BGE embedding:

```dotenv
VECTOR_STORE_BACKEND=milvus
MILVUS_URI=http://localhost:19530
EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5
EMBEDDING_DIMENSION=512
SMOKE_COLLECTION_NAME=phase2_bge_smoke
```

Then run:

```powershell
.venv\Scripts\python.exe -m studio.main smoke-milvus
```

Expected result:

- The smoke command writes two test chunks, searches Milvus, verifies the expected top hit, and cleans up the smoke collection unless `--keep-collection` is provided.
- If Milvus is running in Ubuntu/WSL, Windows can call the service through `localhost:19530` as long as the port is exposed.

## 3. Real Collection Workflow

After Milvus smoke passes, validate the main RAG workflow:

```powershell
.venv\Scripts\python.exe -m studio.main ingest --path examples/docs --collection langgraph_notes
.venv\Scripts\python.exe -m studio.main collections
.venv\Scripts\python.exe -m studio.main create --topic "LangGraph Agentic RAG" --collection langgraph_notes
.venv\Scripts\python.exe -m studio.main status --task-id <task_id>
.venv\Scripts\python.exe -m studio.main export --task-id <task_id> --format markdown
.venv\Scripts\python.exe -m studio.main export --task-id <task_id> --format json
.venv\Scripts\python.exe -m studio.main evaluate --golden-set examples/golden_set.yaml --collection langgraph_notes
```

Expected result:

- `ingest` returns chunk counts and PDF reports when PDFs are present.
- `create` returns `article`, `citations`, `task_id`, `status`, quality summaries, and metadata summaries for enabled optional features.
- `status` and JSON export do not include API keys or retrieved chunk content.
- `evaluate` returns a JSON report with total cases, pass counts, coverage, citation accuracy, failures, recommendations, and optional delivery metadata.

## 4. Optional Real Providers

Real writer and critic providers are opt-in. Keep API key values empty in committed files and set local values only in `.env` or environment variables:

```dotenv
MODEL_PROVIDER=deepseek
DEEPSEEK_BASE_URL=
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL_NAME=deepseek-chat

MODEL_PROVIDER=qwen
QWEN_BASE_URL=
QWEN_API_KEY=
QWEN_MODEL_NAME=qwen-plus

MODEL_PROVIDER=doubao
DOUBAO_BASE_URL=
DOUBAO_API_KEY=
DOUBAO_MODEL_NAME=doubao-lite

CRITIC_PROVIDER=deepseek
CRITIC_MODEL_NAME=deepseek-chat
```

Only one `MODEL_PROVIDER` should be active in a real run. On call or parsing failure, the workflow falls back to deterministic writer or rules critic and records the fallback reason.

## 5. LangSmith Metadata-only Evaluation

LangSmith evaluation sending is disabled by default. To validate it manually:

```dotenv
TRACE_MODE=metadata_only
LANGSMITH_EVALUATION=true
LANGSMITH_API_KEY=
LANGSMITH_DATASET_NAME=agentic-rag-content-studio-golden
LANGSMITH_PROJECT=agentic-rag-content-studio
```

Run:

```powershell
.venv\Scripts\python.exe -m studio.main evaluate --golden-set examples/golden_set.yaml --collection langgraph_notes
```

Expected result:

- With a valid key, the report includes an `evaluation_delivery_summary` showing submitted case count.
- Without a key, the report records a skipped delivery summary and still returns the local JSON evaluation report.
- Payloads sent to LangSmith are metadata-only: case id, retrieval hit, citation accuracy, coverage, missing metadata, and recommendations.

## 6. Optional Agentic + MCP Metadata Tools

MCP tool calls are off by default. For local fake metadata tools:

```dotenv
GRAPH_MODE=agentic
MCP_TOOLS_MODE=metadata_only
```

For a real server-backed adapter:

```dotenv
GRAPH_MODE=agentic
MCP_TOOLS_MODE=server_metadata_only
MCP_SERVER_URL=
MCP_ALLOWED_TOOLS=resolve_source_metadata
MCP_TIMEOUT_SECONDS=5
```

Expected result:

- Tool summaries appear in `status`, JSON export, and metadata-only trace.
- Tool payloads contain citation id, chunk id, source, and metadata keys only.
- Tool failures, denials, timeouts, or non-JSON responses do not interrupt article creation.

## 7. Cleanup

When the demo collection is no longer needed:

```powershell
.venv\Scripts\python.exe -m studio.main drop-collection --collection langgraph_notes --yes
.venv\Scripts\python.exe -m studio.main drop-collection --collection demo_notes --yes
```

Generated local stores live under `data/indexes/` and `data/runs/`; they are runtime artifacts and should not be committed.
