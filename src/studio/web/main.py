from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from studio import __version__
from studio.config import StudioConfig
from studio.demo import run_local_demo
from studio.doctor import build_doctor_report
from studio.evaluation import run_evaluation_report
from studio.release import build_release_info
from studio.studio import ContentStudio


class DemoRequest(BaseModel):
    path: str = "examples/portfolio_docs"
    golden_set: str = "examples/portfolio_golden_set.yaml"
    collection: str = "portfolio_demo"
    topic: str = "Agentic RAG 内容工作流"


class IngestRequest(BaseModel):
    path: str
    collection: str


class CreateRequest(BaseModel):
    topic: str
    collection: str


class EvaluateRequest(BaseModel):
    golden_set: str
    collection: str


def create_app(root_dir: str | Path | None = None) -> FastAPI:
    root = Path(root_dir) if root_dir is not None else Path.cwd()
    app = FastAPI(title="MultiAgent Content Studio Portfolio Demo", version=__version__)

    def config() -> StudioConfig:
        return StudioConfig(
            root_dir=root,
            index_dir=root / "data" / "indexes",
            runs_dir=root / "data" / "runs",
            vector_store_backend="local",
            model_provider="local",
            critic_provider="rules",
            graph_mode="mvp",
            trace_mode="metadata_only",
        )

    def studio() -> ContentStudio:
        return ContentStudio(config())

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _dashboard_html()

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "default_modes": {
                "model_provider": "local",
                "critic_provider": "rules",
                "graph_mode": "mvp",
            },
        }

    @app.get("/api/release-info")
    def release_info() -> dict[str, object]:
        return build_release_info().to_dict()

    @app.get("/api/doctor")
    def doctor() -> dict[str, object]:
        return build_doctor_report(config()).to_dict()

    @app.post("/api/demo")
    def demo(request: DemoRequest) -> dict[str, object]:
        try:
            return run_local_demo(
                root_dir=root,
                docs_path=request.path,
                golden_set_path=request.golden_set,
                collection_name=request.collection,
                topic=request.topic,
            ).to_dict()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_error(exc)) from exc

    @app.post("/api/ingest")
    def ingest(request: IngestRequest) -> dict[str, object]:
        try:
            return asdict(studio().ingest_documents(request.path, request.collection))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_error(exc)) from exc

    @app.post("/api/create")
    def create(request: CreateRequest) -> dict[str, object]:
        try:
            return asdict(studio().create_article(request.topic, request.collection))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_error(exc)) from exc

    @app.get("/api/status/{task_id}")
    def status(task_id: str) -> dict[str, object]:
        try:
            return studio().get_status(task_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Task not found") from exc

    @app.get("/api/export/{task_id}")
    def export(
        task_id: str,
        format: Literal["markdown", "json"] = Query(default="markdown"),
    ):
        try:
            payload = studio().export_article(task_id, format)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Task not found") from exc
        if isinstance(payload, str):
            return PlainTextResponse(payload, media_type="text/markdown; charset=utf-8")
        return payload

    @app.post("/api/evaluate")
    def evaluate(request: EvaluateRequest) -> dict[str, object]:
        try:
            return run_evaluation_report(studio(), request.golden_set, request.collection).to_dict()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_error(exc)) from exc

    return app


app = create_app()


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    if ":" in message:
        return message.split(":", 1)[0]
    return message


def _dashboard_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MultiAgent Content Studio</title>
  <style>
    :root { color-scheme: light; font-family: Inter, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f7f8fa; color: #1f2937; }
    header { padding: 28px 32px; background: #ffffff; border-bottom: 1px solid #d9dee7; }
    main { max-width: 1180px; margin: 0 auto; padding: 24px; display: grid; gap: 18px; }
    h1 { margin: 0 0 8px; font-size: 30px; letter-spacing: 0; }
    h2 { margin: 0 0 12px; font-size: 18px; letter-spacing: 0; }
    p { margin: 0; line-height: 1.6; color: #4b5563; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }
    .card { background: #ffffff; border: 1px solid #d9dee7; border-radius: 8px; padding: 18px; }
    button { border: 0; border-radius: 6px; background: #2563eb; color: white; padding: 10px 14px; cursor: pointer; font-weight: 600; }
    button.secondary { background: #475569; }
    pre { min-height: 180px; white-space: pre-wrap; overflow: auto; background: #111827; color: #d1fae5; padding: 16px; border-radius: 8px; }
    label { display: grid; gap: 6px; font-size: 13px; color: #374151; margin-bottom: 10px; }
    input { border: 1px solid #cbd5e1; border-radius: 6px; padding: 9px 10px; font-size: 14px; }
    .actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
  </style>
</head>
<body>
  <header>
    <h1>MultiAgent Content Studio</h1>
    <p>面向作品集展示的 Agentic RAG 内容工作流：配置诊断、文档索引、引用生成、质量评分与评估报告。</p>
  </header>
  <main>
    <section class="grid">
      <div class="card">
        <h2>发布与配置</h2>
        <p>先确认版本和配置，再运行本地 deterministic demo。</p>
        <div class="actions">
          <button onclick="callApi('/api/release-info')">Release Info</button>
          <button class="secondary" onclick="callApi('/api/doctor')">Doctor</button>
        </div>
      </div>
      <div class="card">
        <h2>一键 Demo</h2>
        <label>Docs Path<input id="docs" value="examples/portfolio_docs"></label>
        <label>Golden Set<input id="golden" value="examples/portfolio_golden_set.yaml"></label>
        <label>Collection<input id="collection" value="portfolio_demo"></label>
        <label>Topic<input id="topic" value="Agentic RAG 内容工作流"></label>
        <button onclick="runDemo()">Run /api/demo</button>
      </div>
    </section>
    <section class="card">
      <h2>结果</h2>
      <pre id="output">点击上方按钮查看 JSON 结果。</pre>
    </section>
  </main>
  <script>
    async function callApi(path) {
      const response = await fetch(path);
      show(await response.json());
    }
    async function runDemo() {
      const response = await fetch('/api/demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: document.getElementById('docs').value,
          golden_set: document.getElementById('golden').value,
          collection: document.getElementById('collection').value,
          topic: document.getElementById('topic').value
        })
      });
      show(await response.json());
    }
    function show(payload) {
      document.getElementById('output').textContent = JSON.stringify(payload, null, 2);
    }
  </script>
</body>
</html>"""


def main() -> None:
    import uvicorn

    uvicorn.run("studio.web.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
