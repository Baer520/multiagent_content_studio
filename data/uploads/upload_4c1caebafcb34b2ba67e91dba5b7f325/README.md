# 漫荐 — 智能漫画推荐网站

一个轻量级、纯静态单页漫画推荐网站，用于个人作品集展示。无后端、无数据库、无登录——所有数据为虚构内容，通过浏览器 `localStorage` 持久化偏好。重点展示前端交互、用户偏好建模、推荐逻辑、SEO 和 GEO（生成式引擎优化）。

## 功能概览

- **24 部虚构漫画**，覆盖热血、悬疑、治愈、校园、奇幻、赛博朋克、暗黑、冒险、恋爱、日常 10 种风格
- **偏好推荐引擎**：根据浏览、收藏、跳过行为动态调整推荐排序
- **偏好画像面板**：可视化展示标签偏好分数与进度条
- **风格筛选**：按标签快速筛选漫画
- **全部数据本地存储**：偏好通过 `localStorage` 持久化，刷新不丢失
- **SEO 优化**：语义化 HTML、Open Graph 标签、JSON-LD 结构化数据（WebSite、ItemList、FAQPage）
- **GEO 内容区**：面向 AI 搜索优化的可读说明文字

## 技术栈

纯原生 HTML + CSS + JavaScript，零依赖，零构建工具。

## 项目结构

```
manga_recommendation/
├── index.html    # 主页面（SEO meta、JSON-LD、全部页面模块）
├── style.css     # 样式（漫画纸张质感、粗黑描边、响应式布局）
├── script.js     # 逻辑（24 部漫画数据、偏好引擎、推荐排序、交互处理）
├── netlify.toml  # Netlify 静态站部署配置
└── manga-recommendation-requirements.md  # 需求文档
```

## 访问方式

### 在线访问

已部署到 Netlify，可直接访问：

- 生产地址：<https://manga-recommendation.netlify.app>
- 本次部署固定地址：<https://6a0ad81d36e0ab08a9aef3b6--manga-recommendation.netlify.app>

### 本地访问

如果只想在本机查看，直接用浏览器打开 `index.html` 即可。也可以启动本地静态服务后访问 `http://localhost:8080`。

## 本地运行

直接在浏览器打开 `index.html` 即可。或者启动本地静态服务：

```bash
# Python 3
python3 -m http.server 8080

# Node.js (需要安装 http-server)
npx http-server -p 8080
```

然后访问 `http://localhost:8080`。

停止服务：在终端按 `Ctrl + C` 即可。

## 部署

### Netlify

当前项目已部署到 Netlify：

- 站点名称：`manga-recommendation`
- 生产地址：<https://manga-recommendation.netlify.app>
- 发布目录：项目根目录 `.`
- 构建命令：无

如需重新部署：

1. 将项目推送到 GitHub 仓库，或使用 Netlify CLI/Netlify 工具上传当前目录
2. 在 Netlify 中选择该仓库或已有站点
3. 部署设置：
   - **Build command**：留空（无需构建）
   - **Publish directory**：填 `.`
4. 点击 Deploy

### Vercel

1. 将项目推送到 GitHub 仓库
2. 在 Vercel 中导入该仓库
3. 框架预设选择 **Other**（无需构建）
4. 点击 Deploy

### GitHub Pages

1. 将项目推送到 GitHub 仓库
2. 进入仓库 Settings → Pages
3. Source 选择主分支，根目录
4. 保存后即可通过 `https://<用户名>.github.io/<仓库名>` 访问

### 任意静态托管

将 `index.html`、`style.css`、`script.js` 三个文件上传到任意静态文件服务器即可，无需任何服务端环境。

## 使用说明

1. **浏览推荐**：打开页面即可看到 24 部漫画的推荐流，每张卡片显示标题、简介、标签、推荐理由和匹配度。
2. **查看详情**：点击「查看」按钮弹出漫画详情浮层，同时系统自动记录偏好（相关标签 +2）。
3. **收藏漫画**：点击「收藏」按钮，该漫画标签权重 +4，卡片边框变为霓虹粉色。
4. **跳过漫画**：点击「跳过」按钮，漫画降权排至末尾（标签权重 −2）。
5. **风格筛选**：点击风格标签（热血、悬疑等）快速过滤，点击行为计入偏好（+1）。
6. **查看偏好画像**：滚动至「你的偏好画像」区域，查看标签分数进度条和自动生成的偏好总结。
7. **重置偏好**：点击「重置偏好」按钮清空所有本地数据，恢复首次访问状态——适合演示时快速复原。

## 行为权重

| 行为 | 标签权重变化 |
|------|-------------|
| 收藏漫画 | 该漫画每个标签 +4 |
| 查看详情 | 该漫画每个标签 +2 |
| 点击筛选标签 | 该标签 +1 |
| 跳过漫画 | 该漫画每个标签 −2 |

新用户无偏好时，所有漫画默认 50% 匹配度。

## 许可

所有漫画数据为虚构内容，不涉及任何真实漫画版权。
