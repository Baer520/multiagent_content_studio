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

## 3. 运行检查

```powershell
.\scripts\run_checks.ps1
```

该脚本会依次运行：

- `ruff check src tests`
- `unittest discover -s tests`
- `uv lock --check`

## 4. 作品集演示建议

- 默认使用 local deterministic 模式，不需要 API key。
- Web 上传支持 `.md`、`.txt`、`.pdf`。
- 上传后页面会自动把 `Docs Path` 更新为保存目录。
- 可以点击 `Queue Ingest` 展示任务队列状态，再点击 `Create`、`Export`、`Evaluate` 展示完整 RAG 工作流。

## 5. 真实服务扩展

真实 Milvus、DeepSeek/Qwen/豆包、LangSmith 和 MCP server 仍通过 `.env` 显式开启。作品集演示时建议先使用默认本地路径，等基础链路稳定后再展示真实服务接入。
