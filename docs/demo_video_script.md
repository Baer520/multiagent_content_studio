# 演示视频脚本

这份脚本用于录制 3-5 分钟个人作品集演示视频。

## 0:00 - 0:30 项目开场

介绍项目：

> Agentic RAG Content Studio 是一个 Agentic RAG 内容创作系统，展示文档上传、检索、引用校验、质量评分、任务队列、导出和评估报告。

画面展示 README 的作品集入口和架构说明。

## 0:30 - 1:00 配置诊断

在终端运行：

```powershell
.venv\Scripts\python.exe -m studio.main doctor
```

说明 `doctor` 会检查 Milvus、embedding、真实模型、LangSmith 和 MCP 配置是否完整。

## 1:00 - 2:00 Web 上传与任务队列

启动 Web Demo：

```powershell
.venv\Scripts\python.exe -m studio.web.main
```

打开页面后：

1. 点击 `Upload`，上传 `.md` 文档。
2. 确认 `Docs Path` 自动更新。
3. 点击 `Queue Ingest`，展示任务队列返回的 `job_id` 和状态。

讲解重点：上传文件保存到本地 `data/uploads/`，任务队列记录 action、status、payload 和 result。

## 2:00 - 3:00 RAG 主链路

继续在页面点击：

1. `Create`
2. `Status`
3. `Export Markdown`

讲解重点：系统会生成带 citation 的结果，并通过 status 展示 quality summary。

## 3:00 - 4:00 Evaluate

点击 `Evaluate`，展示 evaluation result。

讲解重点：

- golden set 评估 retrieval hit、citation accuracy 和 coverage。
- 不同 Markdown 类型混合到同一个 collection 后，可以扩展 golden set 做分组评估。

## 4:00 - 5:00 收尾

展示：

```powershell
.\scripts\run_checks.ps1
```

总结项目亮点：

- 本地 deterministic 默认路径，稳定可演示。
- 真实 Milvus、模型和 LangSmith 都是 opt-in。
- Web Demo 覆盖 upload、Ingest、Create、Export、Evaluate。
- metadata-only 原则避免泄露 API key、prompt 和 chunk 原文。
