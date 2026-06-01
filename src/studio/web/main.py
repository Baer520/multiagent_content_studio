from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
import socket
import sys
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from studio import __version__
from studio.config import StudioConfig
from studio.demo import run_local_demo
from studio.doctor import build_doctor_report
from studio.evaluation import run_evaluation_report
from studio.release import build_release_info
from studio.studio import ContentStudio


UPLOAD_SUFFIXES = {".md", ".txt", ".pdf"}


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


@dataclass
class WebJob:
    job_id: str
    action: str
    status: str
    created_at: str
    payload: dict[str, object]
    result: dict[str, object] | None = None
    error_summary: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class WebJobQueue:
    jobs: dict[str, WebJob] = field(default_factory=dict)

    def submit(self, action: str, payload: dict[str, object], runner) -> WebJob:
        job = WebJob(
            job_id=f"job_{uuid4().hex}",
            action=action,
            status="queued",
            created_at=datetime.now(UTC).isoformat(),
            payload=dict(payload),
        )
        self.jobs[job.job_id] = job
        job.status = "running"
        try:
            job.result = runner()
            job.status = "succeeded"
        except Exception as exc:  # noqa: BLE001 - web queue should capture safe failures.
            job.status = "failed"
            job.error_summary = _safe_error(exc)
        return job

    def get(self, job_id: str) -> WebJob | None:
        return self.jobs.get(job_id)


def create_app(root_dir: str | Path | None = None) -> FastAPI:
    root = Path(root_dir) if root_dir is not None else Path.cwd()
    app = FastAPI(title="Agentic RAG Content Studio Portfolio Demo", version=__version__)
    app.state.job_queue = WebJobQueue()

    def config() -> StudioConfig:
        configured = StudioConfig.default(root)
        if not configured.web_demo_safe_mode:
            return configured
        return _safe_demo_config(root, configured.web_demo_safe_mode)

    def studio() -> ContentStudio:
        return ContentStudio(config())

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _dashboard_html()

    @app.get("/api/health")
    def health() -> dict[str, object]:
        active = config()
        return {
            "status": "ok",
            "version": __version__,
            "safe_mode": active.web_demo_safe_mode,
            "default_modes": {
                "model_provider": "local",
                "critic_provider": "rules",
                "graph_mode": "mvp",
            },
            "active_modes": {
                "model_provider": active.model_provider,
                "critic_provider": active.critic_provider,
                "graph_mode": active.graph_mode,
                "vector_store_backend": active.vector_store_backend,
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

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...)) -> dict[str, object]:
        upload_dir = root / "data" / "uploads" / f"upload_{uuid4().hex}"
        upload_dir.mkdir(parents=True, exist_ok=True)
        accepted: list[str] = []
        rejected: list[str] = []
        for item in files:
            filename = _safe_filename(item.filename or "uploaded")
            suffix = Path(filename).suffix.lower()
            if suffix not in UPLOAD_SUFFIXES:
                rejected.append(filename)
                continue
            target = upload_dir / filename
            target.write_bytes(await item.read())
            accepted.append(filename)
        return {
            "upload_id": upload_dir.name,
            "path": upload_dir.as_posix(),
            "accepted_files": accepted,
            "rejected_files": rejected,
        }

    @app.post("/api/jobs/ingest")
    def queued_ingest(request: IngestRequest) -> dict[str, object]:
        job = app.state.job_queue.submit(
            "ingest",
            request.model_dump(),
            lambda: asdict(studio().ingest_documents(request.path, request.collection)),
        )
        return job.to_dict()

    @app.post("/api/jobs/create")
    def queued_create(request: CreateRequest) -> dict[str, object]:
        job = app.state.job_queue.submit(
            "create",
            request.model_dump(),
            lambda: asdict(studio().create_article(request.topic, request.collection)),
        )
        return job.to_dict()

    @app.post("/api/jobs/evaluate")
    def queued_evaluate(request: EvaluateRequest) -> dict[str, object]:
        job = app.state.job_queue.submit(
            "evaluate",
            request.model_dump(),
            lambda: run_evaluation_report(studio(), request.golden_set, request.collection).to_dict(),
        )
        return job.to_dict()

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, object]:
        job = app.state.job_queue.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_dict()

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


def _safe_demo_config(root: Path, safe_mode: bool) -> StudioConfig:
    return StudioConfig(
        root_dir=root,
        index_dir=root / "data" / "indexes",
        runs_dir=root / "data" / "runs",
        vector_store_backend="local",
        model_provider="local",
        critic_provider="rules",
        graph_mode="mvp",
        trace_mode="metadata_only",
        web_demo_safe_mode=safe_mode,
    )


app = create_app()


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    if ":" in message:
        return message.split(":", 1)[0]
    return message


def _safe_filename(filename: str) -> str:
    name = Path(filename).name
    safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in name)
    return safe or "uploaded.txt"


def _dashboard_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Agentic RAG Content Studio</title>
  <style>
    :root { color-scheme: light; font-family: Inter, "Segoe UI", sans-serif; }
    body { margin: 0; background: #f6f7f9; color: #18202f; }
    header { padding: 28px 32px; background: #ffffff; border-bottom: 1px solid #d9dee7; }
    main { max-width: 1200px; margin: 0 auto; padding: 24px; display: grid; gap: 18px; }
    h1 { margin: 0 0 8px; font-size: 30px; letter-spacing: 0; }
    h2 { margin: 0 0 12px; font-size: 18px; letter-spacing: 0; }
    h3 { margin: 0 0 8px; font-size: 15px; letter-spacing: 0; }
    p { margin: 0; line-height: 1.6; color: #4b5563; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 16px; }
    .card { background: #ffffff; border: 1px solid #d9dee7; border-radius: 8px; padding: 18px; }
    .metric { display: grid; gap: 4px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; min-height: 78px; }
    .metric strong { font-size: 20px; color: #0f172a; overflow-wrap: anywhere; }
    button { border: 0; border-radius: 6px; background: #2563eb; color: white; padding: 10px 14px; cursor: pointer; font-weight: 600; }
    button.secondary { background: #475569; }
    button.ghost { background: #eef2f7; color: #1f2937; }
    pre { min-height: 260px; white-space: pre-wrap; overflow: auto; background: #111827; color: #d1fae5; padding: 16px; border-radius: 8px; }
    label { display: grid; gap: 6px; font-size: 13px; color: #374151; margin-bottom: 10px; }
    input { border: 1px solid #cbd5e1; border-radius: 6px; padding: 9px 10px; font-size: 14px; }
    .actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
    .workflow { display: grid; gap: 12px; }
    .status-line { color: #475569; font-size: 14px; min-height: 22px; }
  </style>
</head>
<body>
  <header>
    <h1>Agentic RAG Content Studio</h1>
    <p>面向作品集展示的 Agentic RAG 内容工作流：配置诊断、文档索引、引用生成、质量评分、导出与评估报告。</p>
  </header>
  <main>
    <section class="grid">
      <div class="card">
        <h2>发布与配置</h2>
        <p>先确认版本和配置。默认 safe mode 会强制 local；设置 WEB_DEMO_SAFE_MODE=false 后读取 .env。</p>
        <div class="actions">
          <button onclick="loadReleaseInfo()">Release Info</button>
          <button class="secondary" onclick="loadDoctor()">Doctor</button>
        </div>
      </div>
      <div class="card workflow">
        <h2>作品集工作流</h2>
        <label>Upload Docs<input id="uploadFiles" type="file" multiple accept=".md,.txt,.pdf"></label>
        <label>Docs Path<input id="docs" value="examples/portfolio_docs"></label>
        <label>Golden Set<input id="golden" value="examples/portfolio_golden_set.yaml"></label>
        <label>Collection<input id="collection" value="portfolio_demo"></label>
        <label>Topic<input id="topic" value="Agentic RAG 内容工作流"></label>
        <div class="actions">
          <button class="secondary" onclick="uploadDocs()">Upload</button>
          <button onclick="runDemo()">一键 /api/demo</button>
          <button class="secondary" onclick="runIngest()">Ingest</button>
          <button class="secondary" onclick="runQueuedIngest()">Queue Ingest</button>
          <button class="secondary" onclick="runCreate()">Create</button>
          <button class="ghost" onclick="runEvaluate()">Evaluate</button>
        </div>
        <div class="actions">
          <button class="ghost" onclick="loadStatus()">Status</button>
          <button class="ghost" onclick="loadExport('markdown')">Export Markdown</button>
          <button class="ghost" onclick="loadExport('json')">Export JSON</button>
        </div>
        <p class="status-line" id="statusLine">等待操作。</p>
      </div>
    </section>
    <section class="grid">
      <div class="metric"><span>Task</span><strong id="taskMetric">-</strong></div>
      <div class="metric"><span>Job</span><strong id="jobMetric">-</strong></div>
      <div class="metric"><span>Status</span><strong id="statusMetric">-</strong></div>
      <div class="metric"><span>Provider</span><strong id="providerMetric">-</strong></div>
      <div class="metric"><span>Quality</span><strong id="qualitySummary">-</strong></div>
      <div class="metric"><span>Evaluation</span><strong id="evaluationSummary">-</strong></div>
    </section>
    <section class="card">
      <h2>结果</h2>
      <pre id="output">点击上方按钮查看 JSON 或 Markdown 结果。</pre>
    </section>
  </main>
  <script>
    let currentTaskId = '';
    let currentJobId = '';

    async function callApi(path) {
      setBusy(path);
      const response = await fetch(path);
      await showResponse(response);
    }

    async function loadReleaseInfo() {
      await callApi('/api/release-info');
      await refreshHealth();
    }

    async function loadDoctor() {
      await callApi('/api/doctor');
      await refreshHealth();
    }

    async function refreshHealth() {
      const response = await fetch('/api/health');
      const payload = await response.json();
      document.getElementById('providerMetric').textContent = payload.active_modes?.model_provider || '-';
      setStatus(payload.safe_mode ? 'Safe mode: local deterministic。' : 'Safe mode 已关闭，正在读取 .env 配置。');
    }

    async function runDemo() {
      setBusy('/api/demo');
      const response = await fetch('/api/demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(basePayload())
      });
      const payload = await showResponse(response);
      if (payload && payload.task_id) {
        currentTaskId = payload.task_id;
        updateMetricsFromDemo(payload);
      }
    }

    async function runIngest() {
      setBusy('/api/ingest');
      const response = await fetch('/api/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: value('docs'),
          collection: value('collection')
        })
      });
      await showResponse(response);
    }

    async function uploadDocs() {
      const files = document.getElementById('uploadFiles').files;
      if (!files.length) return setStatus('请先选择 .md、.txt 或 .pdf 文件。');
      setBusy('/api/upload');
      const form = new FormData();
      for (const file of files) form.append('files', file);
      const response = await fetch('/api/upload', { method: 'POST', body: form });
      const payload = await showResponse(response);
      if (payload && payload.path) {
        document.getElementById('docs').value = payload.path;
        setStatus('上传完成，Docs Path 已更新。');
      }
    }

    async function runQueuedIngest() {
      setBusy('/api/jobs/ingest');
      const response = await fetch('/api/jobs/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: value('docs'),
          collection: value('collection')
        })
      });
      const payload = await showResponse(response);
      if (payload && payload.job_id) {
        currentJobId = payload.job_id;
        document.getElementById('jobMetric').textContent = payload.job_id;
        document.getElementById('statusMetric').textContent = payload.status || '-';
      }
    }

    async function runCreate() {
      setBusy('/api/create');
      const response = await fetch('/api/create', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic: value('topic'),
          collection: value('collection')
        })
      });
      const payload = await showResponse(response);
      if (payload && payload.task_id) {
        currentTaskId = payload.task_id;
        document.getElementById('taskMetric').textContent = payload.task_id;
        document.getElementById('statusMetric').textContent = payload.status || '-';
      }
    }

    async function loadStatus() {
      if (!currentTaskId) return setStatus('请先运行 demo 或 create。');
      setBusy('/api/status/' + currentTaskId);
      const response = await fetch('/api/status/' + currentTaskId);
      const payload = await showResponse(response);
      if (payload) updateMetricsFromStatus(payload);
    }

    async function loadExport(format) {
      if (!currentTaskId) return setStatus('请先运行 demo 或 create。');
      setBusy('/api/export/' + currentTaskId);
      const response = await fetch('/api/export/' + currentTaskId + '?format=' + format);
      if (format === 'markdown') {
        const text = await response.text();
        document.getElementById('output').textContent = text;
        setStatus('已加载 Markdown export。');
        return;
      }
      await showResponse(response);
    }

    async function runEvaluate() {
      setBusy('/api/evaluate');
      const response = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          golden_set: value('golden'),
          collection: value('collection')
        })
      });
      const payload = await showResponse(response);
      if (payload) updateEvaluation(payload);
    }

    function basePayload() {
      return {
        path: value('docs'),
        golden_set: value('golden'),
        collection: value('collection'),
        topic: value('topic')
      };
    }

    async function showResponse(response) {
      const contentType = response.headers.get('content-type') || '';
      const payload = contentType.includes('application/json') ? await response.json() : await response.text();
      document.getElementById('output').textContent = typeof payload === 'string' ? payload : JSON.stringify(payload, null, 2);
      setStatus(response.ok ? '完成。' : '请求失败。');
      return payload;
    }

    function updateMetricsFromDemo(payload) {
      document.getElementById('taskMetric').textContent = payload.task_id || '-';
      document.getElementById('statusMetric').textContent = payload.status?.status || '-';
      document.getElementById('qualitySummary').textContent = payload.status?.quality?.overall ?? '-';
      updateEvaluation(payload.evaluation || {});
    }

    function updateMetricsFromStatus(payload) {
      document.getElementById('taskMetric').textContent = payload.task_id || '-';
      document.getElementById('statusMetric').textContent = payload.status || '-';
      document.getElementById('qualitySummary').textContent = payload.quality?.overall ?? '-';
    }

    function updateEvaluation(payload) {
      const total = payload.total_cases ?? '-';
      const passed = payload.passed_cases ?? '-';
      document.getElementById('evaluationSummary').textContent = passed + '/' + total;
    }

    function value(id) {
      return document.getElementById(id).value;
    }

    function setBusy(label) {
      setStatus('正在请求 ' + label + ' ...');
    }

    function setStatus(message) {
      document.getElementById('statusLine').textContent = message;
    }
  </script>
</body>
</html>"""


def _assert_port_available(host: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError as exc:
            print(
                f"端口 {host}:{port} 已被占用。请直接打开已有服务，或使用 --port 指定其他端口，例如 --port 8001。",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="studio-web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    _assert_port_available(args.host, args.port)

    import uvicorn

    uvicorn.run("studio.web.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
