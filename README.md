# 进阶版课程资料 RAG 问答助手（rag-study-pro）

在 v1「课程资料 RAG 问答助手」基础上升级的一档：从“切块 + 向量/BM25 + 重排”的单轮检索问答，升级为带 **父子分块、多轮指代消解、多查询扩展、MMR 多样性、句子级上下文压缩、增量索引、检索缓存、多轮会话 SSE、反馈与运行统计** 的完整 RAG 应用，并附 98 条评测集与消融实验。

## 与 v1 相比做了什么

| 模块 | v1（rag-course-assistant） | v2 进阶版（本项目） |
| --- | --- | --- |
| 分块 | 按 `##` 切块，最长 420 字 | **父子分块**：父块=小节，子块=句子滑窗 ≤180 字/40 字重叠；子块检索、父块补上下文，同父去重 |
| 索引更新 | 每次全量重建 | **增量索引**：文件 sha256 manifest，只重算新增/修改文档，删除文档同步清理；支持 `--full` |
| 多轮对话 | 单轮问答 | **会话级多轮**：检测“它/那/这个/呢…”等追问，把上一轮问题拼成完整检索问题（指代消解），服务端按 session 保存上下文 |
| 查询理解 | 原问题直接检索 | **多查询扩展**：原问题 + 去虚词关键词 + 领域词表扩展 三路召回，多路 RRF 融合 |
| 重排 | bge-reranker-base | 保留，并对最多 24 个候选统一重排；单轮评测时同一份重排分数同时产出 hybrid+rerank 与 advanced 排名 |
| 上下文组织 | top-4 子块直接拼接 | **MMR 多样性选择** → **父块扩展** → **句子级上下文压缩**（按问题相关度选句，≤220 字） |
| 检索缓存 | 无，每个请求都重复加载 | 线程安全 **LRU 缓存**（默认 128 条），相同问题+参数命中直接返回；`/api/stats` 可看命中率 |
| 前端 | 模式/重排/topN | 可逐项开关改写、多查询、重排、父块、压缩、MMR；学科过滤；展示改写后问题、扩展查询、压缩统计、缓存命中、引用卡片；👍/👎 反馈；一键“多轮追问演示” |
| 评测 | 74 条（53 standard + 21 paraphrase），4 配置 | **98 条**（新增 24 条带 history 的多轮追问），7 个配置，新增 Hit@5/Recall@5/nDCG@10/P50/P95 与追问消融、上下文压缩统计 |
| 测试 | 5 项 | **13 项** pytest：分块、分词、BM25、RRF、改写、扩展、元数据过滤、MMR、压缩、LRU、增量增删改、管线、SSE 接口与反馈 |

## 架构流程

```mermaid
flowchart LR
  U["用户提问 + 会话历史"] --> RW["多轮指代消解改写"]
  RW --> MQ["多查询扩展：原问题 / 关键词 / 领域词表"]
  MQ --> D["向量检索 bge-small-zh top8"]
  MQ --> B["BM25 top8"]
  D --> F["RRF 多路融合 候选池≤24"]
  B --> F
  F --> RR["bge-reranker-base 重排"]
  RR --> MMR["MMR 多样性选择 top4"]
  MMR --> P["父块上下文扩展 + 同父去重"]
  P --> C["句子级上下文压缩 ≤220 字"]
  C --> G["OpenAI 兼容 LLM 流式生成 + [编号] 引用"]
```

数据与索引：48 篇 / 9 学科笔记 → 144 个父块 → 237 个子块（512 维，L2 归一化）→ `.index/`（`vectors.npy`、`children.json`、`parents.json`、`manifest.json`）。

## 目录结构

```
rag-study-pro/
├── app/
│   ├── server.py              # FastAPI：SSE 多轮问答、反馈、统计、会话重置
│   └── static/index.html      # 单文件 Vue 3 界面（本地 vue.global.prod.js）
├── src/ragpro/
│   ├── config.py              # 路径、模型、参数、System Prompt
│   ├── loader.py              # 父子分块（句子滑窗 + 重叠）
│   ├── store.py               # embedding、向量索引、增量入库 manifest
│   ├── textutil.py            # 分句、中文 bigram 分词、关键词抽取、句相关度
│   ├── query.py               # 多轮改写、领域词表、多查询扩展
│   ├── retriever.py           # BM25、混合检索、RRF、多查询候选池
│   ├── reranker.py            # cross-encoder 重排、MMR
│   ├── compressor.py          # 父块扩展、句子级压缩与压缩统计
│   ├── cache.py               # 线程安全 LRU
│   ├── generator.py           # LLM 流式生成 / 离线抽取演示
│   ├── pipeline.py            # 全流程编排
│   └── cli.py                 # ingest / ask（含多轮交互 REPL）
├── data/
│   ├── raw/                   # 48 篇 Markdown 课程笔记
│   └── eval/qa_v1.jsonl       # v1 的 74 条评测题（可追溯）
│       └── qa.jsonl           # 98 条 = 74 + 24 条多轮追问（由 scripts/seed_qa.py 生成）
├── scripts/seed_qa.py         # 生成 qa.jsonl
├── eval/
│   ├── run_eval.py            # 全量评测与消融
│   └── results/               # metrics.csv / per_query.csv / report.md / chart.png
├── tests/test_ragpro.py       # 13 项 pytest
├── requirements.txt
├── .env.example
└── README.md
```

## 快速开始

```bash
cd rag-study-pro
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) 生成评测集（已生成可跳过）并建立索引（首次需下载 embedding / reranker 模型）
PYTHONPATH=src python3 scripts/seed_qa.py
PYTHONPATH=src python3 -m ragpro.cli ingest          # 增量；--full 强制全量重建

# 2) 自动化测试
PYTHONPATH=src:app python3 -m pytest -q

# 3) 离线评测（2 核 CPU 约 6 分钟，重排模型较慢）
PYTHONPATH=src python3 eval/run_eval.py

# 4) 启动服务，浏览器打开 http://127.0.0.1:8012
PYTHONPATH=src:app python3 -m uvicorn server:app --host 127.0.0.1 --port 8012

# 5) 或直接用命令行（不填问题进入多轮交互模式，输入 /reset 清空对话）
PYTHONPATH=src python3 -m ragpro.cli ask "MVCC 的 ReadView 可见性怎么判断？" --show-sources
PYTHONPATH=src python3 -m ragpro.cli ask --no-compress
```

> 不配置 `LLM_API_KEY` 也能跑：服务会返回“离线抽取演示模式”的要点摘要。要接大模型，把 `.env.example` 复制为 `.env` 填 Key 即可（DeepSeek / 通义 / 硅基流动 / 本地 Ollama 等 OpenAI 兼容接口均可）。

## 评测结果

### 评测结果（98 条 = 53 标准 + 21 口语化 + 24 多轮追问）

**全部 98 条：**

| 配置 | Hit@1 | Hit@3 | MRR@10 | nDCG@10 | 平均耗时ms |
| --- | --- | --- | --- | --- | --- |
| dense（向量） | 79.6% | 91.8% | 0.858 | 0.880 | 12.8 |
| bm25 | 93.9% | 98.0% | 0.961 | 0.970 | 1.9 |
| hybrid RRF | 92.9% | 96.9% | 0.949 | 0.959 | 14.6 |
| hybrid + rerank | 92.9% | 98.0% | 0.957 | 0.965 | 2527.3 |
| advanced 全量 | 95.9% | 100.0% | 0.980 | 0.985 | 2797.2 |

**多轮追问 24 条（消融）：**

| 配置 | Hit@1 | MRR@10 | nDCG@10 | 平均耗时ms |
| --- | --- | --- | --- | --- |
| hybrid RRF（不改写） | 83.3% | 0.872 | 0.893 | 14.5 |
| hybrid RRF + 改写（无重排） | 100.0% | 1.000 | 1.000 | 28.8 |
| hybrid + rerank（不改写） | 83.3% | 0.885 | 0.904 | 2099.2 |
| advanced 全量 | 95.8% | 0.979 | 0.985 | 3050.2 |

**结论（诚实版）：**

- **改写是最值钱的组件**：追问子集上 hybrid RRF 从 83.3% → 100.0%（MRR 0.872 → 1.000），平均只多 14ms。
- **重排提升有限但很贵**：全部 98 条 Hit@3 96.9% → 98.0%、MRR 0.949 → 0.957，成本约 2.5s/条；在短笔记 + 强 BM25 语料上更像保险而不是发动机。
- **advanced 全量**：全部 98 条 Hit@1 95.9% / Hit@3 100% / MRR 0.980，相对 hybrid+rerank（不改写）Hit@1 +3.0pp、MRR +0.023；追问子集相对不改写 hybrid+rerank +12.5pp / +0.094。
- **不回避翻车**：追问子集上“仅改写 + RRF”100% 反而比 advanced 95.8% 多中 1 条（id=92，reranker 把语义相近的 RAG 文档排在正确答案前）；单轮也有一条被重排改错。组件不是越多越好，要做消融按场景选型。
- **上下文组织**：平均 3.40 个上下文，671.8 → 621.6 字（每条平均省 6.9%，整体压缩率 92.5%），MMR 同父块去重累计丢 59 个重复子块。
- 完整 13 列指标（含 Hit@5/Hit@10/Recall@5/P50/P95）见 `eval/results/metrics.csv`，逐条见 `per_query.csv`，完整报告 `report.md`，对比图 `chart.png`；原始 v1 指标（74 条、145 片段）仍保留在 v1 仓库，两版分块不同不直接混比。

## 关键接口

- `GET /api/health`：索引规模、LLM 是否启用、缓存统计。
- `POST /api/chat`：`question`、`session_id`、`mode`（dense/bm25/hybrid）、`subject`、`use_rewrite`、`use_multi_query`、`use_rerank`、`use_parent`、`use_compress`、`use_mmr`、`top_n`；返回 SSE：`start → citations → token* → done`。
- `POST /api/feedback`：`request_id` + `rating`（1/-1），写入 `data/feedback.jsonl`。
- `POST /api/reset`：清空某个 `session_id` 的历史。
- `GET /api/stats`：请求数、平均/P50/P95 延迟、缓存命中数、改写次数、反馈计数、最近 5 条请求。

示例：

```bash
curl -N -X POST http://127.0.0.1:8012/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"那如果是超时重传，窗口和阈值又怎么变？","session_id":"demo","history_turns":1}'
```

多轮追问需要在同一 `session_id` 下先问上一句（如“TCP 收到三个重复 ACK 后会发生什么？快恢复怎么调整窗口？”），服务端会自动保存改写后的完整问题供下一轮使用。

## 设计取舍与不足

- **确定性改写而非 LLM 改写**：规则检测 + 上一轮问题拼接，零延迟零成本、可离线评测；代价是对跨度过大或高度省略的追问效果有限，后续可加可选的 LLM 改写并配合缓存。
- **领域词表扩展**：`query.py` 内置 40+ 组考研/面试高频词表，可解释、可单测；在 48 篇小语料上 BM25 本身很强，所以单轮提升有限，但能补足口语化 query 与术语之间的鸿沟。
- **重排耗时**：`bge-reranker-base` 在 2 核 CPU 上约 2~3 秒/次，是端到端延迟的大头；线上用候选池上限 24 + LRU 缓存控制，高并发场景应换 GPU 或更小的模型。
- **内存占用**：embedding + reranker ONNX 模型同时加载约需 1.5~2GB 内存，2 核 4GB 云主机上不要同时跑评测和服务。
- **评测集规模**：98 条自建题，结论只对本套课程笔记成立；文档级指标按 top-10 子块去重成文档列表计算。
- **服务会话在内存中**：多实例部署时应换成 Redis 保存历史；当前用于单机演示与面试展示。