# GitHub 上传与维护指南（进阶版 rag-study-pro）

## 当前状态

- 仓库地址：**https://github.com/lkz12345/rag-study-pro**（public，默认分支 `main`）
- 作者已重写为：`李扩治 <236563400+lkz12345@users.noreply.github.com>`（不暴露 QQ 邮箱）
- 已推送全部代码、测试、342 条评测集（核心 98 + 扩展 204 + 40 无答案）、拒答与答案级评测脚本、结果与文档（完整提交历史见仓库 Commits 页）。
- 第一版仓库仍在：https://github.com/lkz12345/rag-course-assistant

你不需要再做任何上传操作，直接打开上面链接就能看到。下面内容留作以后自己改代码时用。

## 以后在 Windows 上改代码怎么同步

### 方式 A：克隆下来改（推荐，需要本机装了 Git）

```powershell
cd C:\Users\lenovo\Documents
git clone https://github.com/lkz12345/rag-study-pro.git
cd rag-study-pro
# 改代码后：
git add .
git commit -m "describe your change"
git push
```

第一次 push 如果提示登录，选 “Sign in with your browser” 用 `lkz12345` 账号授权即可（浏览器已登录过该账号）。

### 方式 B：不装 Git，直接在网页上传

1. 打开 https://github.com/lkz12345/rag-study-pro
2. 点 **Add file → Upload files**，把修改后的文件或整个文件夹拖进去
3. 页面下方填一句说明，点 **Commit changes**（默认提交到 main 分支）

> 网页上传不能上传 `.index/`（运行产物，不需要上传）；如果上传整个项目文件夹，注意别把 `.env`（含 API Key）传上去，`.gitignore` 已忽略它。

## 本地跑起来（Windows PowerShell）

```powershell
cd rag-study-pro
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:PYTHONPATH = "src;app"
python -m ragpro.cli ingest
python -m pytest -q
python -m uvicorn server:app --host 127.0.0.1 --port 8012
```

浏览器打开 http://127.0.0.1:8012 。

> PowerShell 里 `$env:PYTHONPATH` 用分号 `;` 分隔（Linux/macOS 是冒号 `:`）。如果 PowerShell 禁止激活脚本，先执行 `Set-ExecutionPolicy -Scope Process RemoteSigned`。

接大模型：

```powershell
Copy-Item .env.example .env
notepad .env   # 填入 LLM_API_KEY 后保存，重新启动服务
```

不填 Key 也能跑，页面顶部会显示“离线抽取演示模式”。

## 仓库设置（已完成，可检查）

- Description：进阶版课程资料 RAG 问答助手：父子分块 + 增量索引 + 多轮改写 + 多查询扩展 + 重排 + MMR + 上下文压缩 + 多轮 SSE + 342 条评测消融 + 低置信拒答
- Topics：rag, llm, fastapi, vue3, bm25, reranker, bge, query-rewriting, ablation
- 建议置顶仓库：GitHub 个人主页 → Customize your pins → 勾选 `rag-study-pro` 和 `rag-course-assistant`

## 常见问题

- **GitHub 打不开**：之前遇到过本机浏览器访问 GitHub 不稳定，可以先用手机浏览器登录 `lkz12345` 查看仓库是否公开；电脑端可等网络恢复或换网络。
- **push 被拒（rejected）**：先 `git pull --rebase origin main` 再 `git push`。
- **修改了笔记或代码后索引不一致**：重新执行 `python -m ragpro.cli ingest`，它会自动增量更新；若改了切块参数或模型，加 `--full` 全量重建。
- **换了 embedding/reranker 模型**：首次运行会自动下载新模型；旧缓存需要 `cache.clear()` 或重启服务。
- **别忘了**：`.env`、`.index/`、`data/feedback.jsonl` 都已被 `.gitignore` 忽略，不要强制 `git add -f` 提交上去。