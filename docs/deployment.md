# 部署与本地演示指南

这份文档面向个人作品集展示，目标是让评审或面试官快速跑起 Web Demo。

## 1. 安装依赖

```powershell
uv sync --extra web
```

开发和测试场景建议使用：

```powershell
uv sync --extra dev
```

## 2. 启动 Web Demo

```powershell
.venv\Scripts\python.exe -m studio.web.main
```

等价命令格式是 `python -m studio.web.main`，推荐使用项目 `.venv` 中的 Python。

打开：

```text
http://127.0.0.1:8000/
```

如果 8000 端口已被占用，可以改用：

```powershell
.venv\Scripts\python.exe -m studio.web.main --port 8001
```

也可以使用脚本：

```powershell
.\scripts\run_web_demo.ps1 -Port 8001
```

## 3. Safe Mode 与真实模型

Web Demo 默认启用：

```dotenv
WEB_DEMO_SAFE_MODE=true
```

该模式会强制使用 local deterministic writer、rules critic 和 local vector store，适合面试和作品集演示。

如果要让 Web 页面读取 `.env` 中的真实配置，例如：

```dotenv
WEB_DEMO_SAFE_MODE=false
MODEL_PROVIDER=deepseek
DEEPSEEK_BASE_URL=
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL_NAME=deepseek-chat
```

修改 `.env` 后需要重启 Web 服务。页面的 `Provider` 摘要卡会显示当前实际使用的 provider。

## 4. 运行检查

```powershell
.\scripts\run_checks.ps1
```

该脚本会依次运行：

- `ruff check src tests`
- `unittest discover -s tests`
- `uv lock --check`

## 5. 作品集演示建议

- 默认使用 local deterministic 模式，不需要 API key。
- Web 上传支持 `.md`、`.txt`、`.pdf`。
- 上传后页面会自动把 `Docs Path` 更新为保存目录。
- 可以点击 `Queue Ingest` 展示任务队列状态，再点击 `Create`、`Export`、`Evaluate` 展示完整 RAG 工作流。

## 6. 真实服务扩展

真实 Milvus、DeepSeek/Qwen/豆包、LangSmith 和 MCP server 仍通过 `.env` 显式开启。作品集演示时建议先使用默认本地路径，等基础链路稳定后再展示真实服务接入。
