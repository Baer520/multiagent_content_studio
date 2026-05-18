# 变更日志

## 0.3.0 - 个人作品集 Web Demo

本版本把项目从 CLI/internal-alpha 演示推进到“GitHub 作品集 + FastAPI Web Demo”形态，方便面试官或评审快速理解、运行和体验主链路。

### 新增

- FastAPI Web Demo：提供 `/api/health`、`/api/doctor`、`/api/demo`、`/api/ingest`、`/api/create`、`/api/status/{task_id}`、`/api/export/{task_id}` 和 `/api/evaluate`。
- 静态 dashboard：首页可触发 `release-info`、`doctor` 和 `/api/demo`。
- Web 上传：支持 `.md`、`.txt`、`.pdf` 上传到本地 `data/uploads/`。
- Web 任务队列：支持 queued ingest，并可通过 `/api/jobs/{job_id}` 查询任务状态。
- 中文作品集文档：`docs/portfolio_story.md` 和 `docs/demo_script.md`。
- 部署与演示材料：`docs/deployment.md`、`docs/demo_video_script.md`、`scripts/run_web_demo.ps1` 和 `scripts/run_checks.ps1`。
- 作品集示例数据：`examples/portfolio_docs/` 和 `examples/portfolio_golden_set.yaml`。
- `web` 可选依赖组，包含 `fastapi` 和 `uvicorn`。

### 变更

- 包版本升级到 `0.3.0`。
- README 增加作品集展示入口、Web Demo 命令和核心演示路径。
- `dev` 依赖包含 FastAPI 测试所需依赖，确保默认测试命令可直接覆盖 Web API。

### 验证

- `.venv\Scripts\ruff.exe check src tests`
- `.venv\Scripts\python.exe -m unittest discover -s tests`
- `$env:UV_CACHE_DIR='.uv-cache'; uv lock --check`

## 0.2.0 - 内部 Alpha 发布收口

- 新增 `doctor`、`demo` 和 `release-info` 命令。
- 新增真实服务验收指南和中文发布检查清单。
- 建立内部 Alpha 发布验收路径。
