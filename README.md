# 进阶版课程资料 RAG 问答助手（rag-study-pro）

在 v1「课程资料 RAG 问答助手」基础上升级的一档：从“切块 + 向量/BM25 + 重排”的单轮检索问答，升级为带 **父子分块、多轮指代消解、多查询扩展、MMR 多样性、句子级上下文压缩、增量索引、检索缓存、多轮会话 SSE、反馈与运行统计** 的完整 RAG 应用，并附 342 条评测集（含 40 条无答案题）、低置信拒答、真实 DeepSeek 抽样答案评测（120 条）与答案级评测脚本。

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
| 评测 | 74 条（53 standard + 21 paraphrase），4 配置 | **342 条**：核心 98 条（53 standard + 21 paraphrase + 24 followup）+ 144 section + 48 docsum + 12 multihop + 40 无答案题；7 个配置消融，输出 Hit@1/3/5/10、Recall@5、MRR@10、nDCG@10、P50/P95 |
| 拒答与答案级评测 | 无 | **低置信拒答**（reranker top_score 阈值，标定 0.20，标题字面命中免拒答，精确小节标题命中强制注入父块）；`run_answer_eval.py` 统计拒答率/误拒率/引用有效率/引用句字符重合代理/来源命中/TTFT/估算 token，可选 LLM 评委 |
| 测试 | 5 项 | **16 项** pytest：分块、分词、BM25、RRF、改写、扩展、元数据过滤、MMR、压缩、LRU、增量增删改、管线、SSE 接口与反馈、mock LLM SSE 解析、低置信拒答 |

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
  C --> Q{"top_score < 阈值且未命中标题?"}
  Q -->|是| R["直接拒答：根据现有资料无法回答"]
  Q -->|否| G["OpenAI 兼容 LLM 流式生成 + [编号] 引用"]
```

数据与索引：48 篇 / 9 学科笔记 → 144 个父块 → 237 个子块（512 维，L2 归一化）→ `.index/`（`vectors.npy`、`children.json`、`parents.json`、`manifest.json`）。

## 目录结构

```
rag-study-pro/
├── app/
│   ├── server.py              # FastAPI：SSE 多轮问答、反馈、统计、会话重置
│   └── static/index.html      # 单文件 Vue 3 界面（本地 vue.global.prod.js）
├── src/ragpro/
│   ├── config.py              # 路径、模型、参数、拒答阈值、System Prompt
│   ├── loader.py              # 父子分块（句子滑窗 + 重叠）
│   ├── store.py               # embedding、向量索引、增量入库 manifest
│   ├── textutil.py            # 分句、中文 bigram 分词、关键词抽取、句相关度
│   ├── query.py               # 多轮改写、领域词表、多查询扩展
│   ├── retriever.py           # BM25、混合检索、RRF、多查询候选池
│   ├── reranker.py            # cross-encoder 重排、MMR
│   ├── compressor.py          # 父块扩展、句子级压缩与压缩统计
│   ├── cache.py               # 线程安全 LRU
│   ├── generator.py           # LLM 流式生成 / 离线抽取演示
│   ├── pipeline.py            # 全流程编排 + 低置信拒答
│   └── cli.py                 # ingest / ask（含多轮交互 REPL）
├── data/
│   ├── raw/                   # 48 篇 Markdown 课程笔记
│   └── eval/
│       ├── qa_v1.jsonl        # v1 的 74 条评测题（可追溯）
│       ├── qa_core.jsonl      # 核心 98 条 = 74 + 24 多轮追问（scripts/seed_qa.py 生成）
│       └── qa.jsonl           # 扩展 342 条（scripts/expand_qa.py 生成）
├── scripts/
│   ├── seed_qa.py             # 生成核心 98 条 qa_core.jsonl
│   └── expand_qa.py           # 扩展为 342 条：section/docsum/multihop/unanswerable
├── eval/
│   ├── run_eval.py            # 检索全量评测与消融（302 条可检索题）
│   ├── calibrate_abstain.py   # 拒答阈值标定
│   ├── run_answer_eval.py     # 答案级评测（拒答/引用/TTFT/token，可选 LLM 评委）
│   └── results/               # metrics.csv / per_query.* / report.md / chart.png / answer_eval.* / abstain_scores.jsonl
├── tests/test_ragpro.py       # 16 项 pytest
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
PYTHONPATH=src python3 scripts/seed_qa.py            # 核心 98 条 -> qa_core.jsonl
PYTHONPATH=src python3 scripts/expand_qa.py          # 扩展 342 条 -> qa.jsonl
PYTHONPATH=src python3 -m ragpro.cli ingest          # 增量；--full 强制全量重建

# 2) 自动化测试
PYTHONPATH=src:app python3 -m pytest -q

# 3) 检索评测（302 条可检索题，2 核 CPU 约 15 分钟，重排模型较慢）
PYTHONPATH=src python3 eval/run_eval.py
#    拒答阈值标定 + 答案级评测（可先用抽样看速度，再全量）
PYTHONPATH=src python3 eval/calibrate_abstain.py --answerable-sample 60
PYTHONPATH=src python3 eval/run_answer_eval.py --sample-answerable 80
#    配置真实 LLM_API_KEY 后可加 --judge 让 LLM 按 1~5 分评忠实度/引用/正确性
#    PYTHONPATH=src python3 eval/run_answer_eval.py --judge

# 4) 启动服务，浏览器打开 http://127.0.0.1:8012
PYTHONPATH=src:app python3 -m uvicorn server:app --host 127.0.0.1 --port 8012

# 5) 或直接用命令行（不填问题进入多轮交互模式，输入 /reset 清空对话）
PYTHONPATH=src python3 -m ragpro.cli ask "MVCC 的 ReadView 可见性怎么判断？" --show-sources
PYTHONPATH=src python3 -m ragpro.cli ask --no-compress
```

> 不配置 `LLM_API_KEY` 也能跑：服务会返回“离线抽取演示模式”的要点摘要。要接大模型，把 `.env.example` 复制为 `.env` 填 Key 即可（DeepSeek / 通义 / 硅基流动 / 本地 Ollama 等 OpenAI 兼容接口均可）。

## 评测结果

### 检索评测（扩展后 302 条可检索题；另有 40 条无答案题走拒答评测）

| 配置 | Hit@1 | Hit@3 | MRR@10 | nDCG@10 | 平均耗时ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense（向量） | 85.8% | 93.7% | 0.898 | 0.909 | 12.2 |
| bm25 | 95.0% | 99.0% | 0.970 | 0.978 | 1.9 |
| hybrid RRF | 94.7% | 97.7% | 0.964 | 0.972 | 14.2 |
| hybrid + rerank | 97.7% | 99.3% | 0.986 | 0.989 | 2522.2 |
| advanced 全量 | 98.7% | 100.0% | 0.993 | 0.995 | 2639.7 |

- 342 条 = 原有核心 98 条（53 standard + 21 paraphrase + 24 followup）+ 144 条按 `##` 小节标题自动生成的 section 题 + 48 条文档综述 docsum + 12 条手工跨文档 multihop + 40 条手工无答案题。section/docsum 尚未人工复核，权重应低于原核心 98 条与手工题。
- 原有 98 条核心集指标保持不变（advanced Hit@1 95.9% / MRR 0.980 / nDCG 0.985）；144 条 section 在精确小节标题注入后 advanced Hit@1 100.0%（hybrid+rerank 也 100.0%），48 条 docsum 100%，12 条 multihop 文档级 Hit@1 100%、Recall@5 100%。全量 302 条 advanced 98.7% 中包含 144 条“题面直接点名小节标题”的模板题，核心 98 条口径更能代表无标题泄漏的检索能力。
- followup 24 条仍是“改写最值钱”：hybrid RRF 83.3% → 仅改写 + RRF 100.0% → advanced 95.8%；重排在追问上略输给“仅改写 + RRF”的负收益仍保留在 `report.md`，没有藏。
- 上下文：平均 3.31 个上下文，664.6 → 601.8 字（每条平均省 8.6%，整体压缩率 90.6%），MMR 同父块累计去重 209 个重复子块。

### 拒答阈值与真实 LLM 答案级评测（DeepSeek `deepseek-chat`，120 条分层抽样）

- 阈值标定：`eval/calibrate_abstain.py` 在 40 条无答案 + 60 条分层有答案题上采集 reranker top_score；默认阈值 **0.20**，标定样本有答案题 60/60 作答、无答案题 28/40 被阈值直接拒答（TNR 70.0%）；其余无答案题由真实 LLM 按提示词拒答，因此比 0.25 少误伤 paraphrase。若调到 0.58 可到 TNR 95%，但会误拒约 13% 有答案题，因此默认选保守值；问题字面命中任何小节/文档标题时免拒答。
- 小节标题精确注入：问题字面包含某 `##` 小节标题时，在重排后把该小节父块强制放到候选与上下文最前（仍受 subject 过滤与 top-N 上限约束，标题按长到短匹配避免短标题重复注入），修复“请概括「并发问题」/「拥塞控制」这一节”检索到错文档或同文档错小节的问题；`tests/test_ragpro.py` 有对应单测。
- 真实 LLM 抽样 120 条（全部 40 条无答案 + 80 条分层有答案，DeepSeek 流式生成 + LLM 评委）：**无答案题完全拒答率 100.0%**（28 条阈值直接拒答 + 12 条 LLM 按提示词拒答）；有答案题完全误拒 **0.0%**（0/80，另有 2 条先答一半再声明资料不足），严格作答率 97.5%（78/80）；引用编号有效率 100%，引用句字符二元组支撑率 85.0%（80 条有答案题，代理指标），来源命中 100%；LLM 评委（80 条未完全拒答的有答案题）：忠实度 4.98 / 引用准确 5.00 / 正确性 4.86（评委有宽大倾向，仅作参考）；全流程到首 token 平均约 3.00s（主要是本地检索+重排约 2.6s），生成阶段平均约 0.82s/条（有答案题；全样本 0.60s），平均估算 tokens 约 158/条（有答案题；全样本 111）。
- 失败归因与修复复核：上一轮 3 条完全误拒已修复——id=62（paraphrase）因阈值 0.25 误伤（top_score=0.210），阈值调为 0.20 后正常作答；id=145（「并发问题」检索到错文档）与 id=196（「拥塞控制」同文档错小节）由小节标题精确注入修复。剩余 2 条部分拒答（id=25、294）核对原文后发现是**参考答案超出语料**：`os/memory.md` 只写了 FIFO 会出现 Belady 异常、没解释原因；`os/schedule.md` 只写了时间片轮转按时间片依次调度、没写时间片用完触发切换的机制；模型如实说明资料不足是正确行为，不改写语料迁就评测。离线基线（未接 Key）保留在 `eval/results/answer_eval.offline.*`。
- 40 条逐条抽检：固定种子分层抽 32 条有答案题 + 8 条无答案题，逐条对照检索上下文、原始笔记与参考答案；**事实错误 0、引用编号错配 0、无依据编造 0**，有答案题 28 条直接通过、1 条轻微漏项（id=42 未列饿汉式）、2 条按资料正确部分拒答（id=25/294 参考超出语料）、1 条有范围保留（id=302 资料未展开全连接层对比）；8/8 无答案题正确拒答。属于 **AI 辅助逐条复核，不等同独立真人盲审**，记录见 `docs/真实评测答案抽检记录-40条.md`、`eval/results/answer_audit_40.jsonl`。
- 真实 LLM 链路：`generator.stream_llm` 已按 OpenAI 兼容 `/chat/completions`（stream=true）实现并加了 mock SSE 单测；本机已配置 DeepSeek Key 跑通上述 120 条真实抽样（`offline_mode=false`）。尚未跑全量 342 条真实生成（2 核 CPU 约需 20 分钟且消耗 API 额度）；不要把抽样结果写成全量。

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
- **评测集规模与质量**：共 342 条，但 192 条 section/docsum 是模板自动生成、未人工复核；无答案题 40 条，拒答阈值在同一批无答案题上标定又评测，TNR 会偏乐观，应另留未见无答案题验证。
- **拒答靠单一 reranker 阈值**：剩余漏拒集中在语料外但术语相近的问题（gRPC、Kubernetes、MySQL 分库分表等）；阈值高了又误拒 paraphrase（如 id=62 在 0.25 下被拒），当前用 0.20 + 小节标题字面匹配免拒答 + LLM 提示词拒答缓解，后续仍需 NLI/LLM verifier 二阶段判定。
- **真实 LLM 只跑了 120 条抽样**：全量 342 条尚未跑；LLM 评委存在宽大倾向（对部分拒答/轻微漏项仍偏宽），4.86/5 不能写成人工正确率；补做了 40 条 AI 辅助逐条抽检（0 事实错误/0 引用错配，1 条轻微漏项），但仍不等同独立真人盲审。
- **服务会话在内存中**：多实例部署时应换成 Redis 保存历史；当前用于单机演示与面试展示。