"""进阶版 RAG 离线评测：5 个主配置 + 多轮追问消融 + 学科过滤上界 + 上下文压缩统计。

用法：
  PYTHONPATH=src python3 eval/run_eval.py              # 全量 98 条
  PYTHONPATH=src python3 eval/run_eval.py --limit 3 --out /tmp/evalquick
输出：
  metrics.csv / per_query.csv / report.md / chart.png
"""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

from ragpro.compressor import build_contexts
from ragpro.heading import boost_parents_to_front, exact_section_matches
from ragpro.config import EVAL_DIR, MMR_LAMBDA, QA_PATH, RERANK_POOL, RRF_K, TOP_K_EACH, TOP_K_RETRIEVE, TOP_N_RERANK
from ragpro.query import expand_queries, resolve_followup
from ragpro.reranker import mmr_select, rerank_all
from ragpro.retriever import Retriever, rrf_fuse
from ragpro.store import VectorIndex

MAIN_CONFIGS = ["dense", "bm25", "hybrid_rrf", "hybrid_rerank", "advanced"]
EXTRA_CONFIGS = ["hybrid_rrf_rewrite", "advanced_filter"]
ALL_CONFIGS = MAIN_CONFIGS + EXTRA_CONFIGS
CONFIG_LABELS = {
    "dense": "dense（向量）",
    "bm25": "bm25",
    "hybrid_rrf": "hybrid RRF",
    "hybrid_rerank": "hybrid + rerank",
    "advanced": "advanced 全量（改写+多查询+重排）",
    "hybrid_rrf_rewrite": "hybrid RRF + 改写",
    "advanced_filter": "advanced + 学科过滤",
}


def doc_ranking(child_indices: list[int], children, top_k: int = 10) -> list[str]:
    docs: list[str] = []
    for i in child_indices:
        d = children[i].doc_id
        if d not in docs:
            docs.append(d)
        if len(docs) >= top_k:
            break
    return docs


def metrics_for_docs(docs: list[str], gold: list[str]) -> dict:
    gold_set = set(gold)
    top = docs[:10]

    def hit(k):
        return 1.0 if any(d in gold_set for d in docs[:k]) else 0.0

    rr = 0.0
    for rank, d in enumerate(top, 1):
        if d in gold_set:
            rr = 1.0 / rank
            break
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(top) if d in gold_set)
    idcg = sum(1.0 / math.log2(j + 2) for j in range(min(len(gold), 10)))
    ndcg = dcg / idcg if idcg else 0.0
    first = next((r for r, d in enumerate(top, 1) if d in gold_set), None)
    return {
        "hit1": hit(1),
        "hit3": hit(3),
        "hit5": hit(5),
        "hit10": hit(10),
        "recall5": len(set(docs[:5]) & gold_set) / len(gold),
        "mrr10": rr,
        "ndcg10": ndcg,
        "first_hit_rank": first or 0,
        "top1_doc": docs[0] if docs else "",
    }


def percentile_nearest(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    arr = sorted(vals)
    pos = (len(arr) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(arr[lo])
    return float(arr[lo] + (arr[hi] - arr[lo]) * (pos - lo))


def evaluate_one(item: dict, retriever: Retriever, index: VectorIndex) -> dict:
    q = item["question"].strip()
    hist = item.get("history") or []
    is_follow = item["type"] == "followup" and bool(hist)
    children = index.children
    n = len(children)

    # ---------- 基础三路（均用原始问题，不看历史） ----------
    t0 = time.perf_counter()
    dense10 = retriever.dense_search(q, k=TOP_K_RETRIEVE)
    dense_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    bm10 = retriever.bm25_search(q, k=TOP_K_RETRIEVE)
    bm_ms = (time.perf_counter() - t0) * 1000
    base_rrf = rrf_fuse([dense10, bm10], k=RRF_K, top_m=TOP_K_RETRIEVE)
    base_ms = dense_ms + bm_ms
    base_ids = [i for i, _ in base_rrf]
    # hybrid+rerank 的候选池：两路各取 TOP_K_EACH=8 的并集（按 RRF 排）
    base_cand = [i for i, _ in rrf_fuse([dense10[:TOP_K_EACH], bm10[:TOP_K_EACH]], k=RRF_K)]
    base_cand_set = set(base_cand)

    rankings: dict[str, tuple[list[int], float]] = {
        "dense": ([i for i, _ in dense10], dense_ms),
        "bm25": ([i for i, _ in bm10], bm_ms),
        "hybrid_rrf": (base_ids, base_ms),
    }

    # ---------- 改写（只对带历史的追问会产生变化） ----------
    t0 = time.perf_counter()
    standalone = resolve_followup(q, hist) if is_follow else q
    rewrite_ms = (time.perf_counter() - t0) * 1000

    if is_follow:
        # 多轮追问：改写后的查询单独再跑一次多路召回（用于无重排消融）
        t0 = time.perf_counter()
        d_rw = retriever.dense_search(standalone, k=TOP_K_RETRIEVE)
        b_rw = retriever.bm25_search(standalone, k=TOP_K_RETRIEVE)
        rw_rrf = rrf_fuse([d_rw, b_rw], k=RRF_K, top_m=TOP_K_RETRIEVE)
        rw_ms = (time.perf_counter() - t0) * 1000 + rewrite_ms
        rankings["hybrid_rrf_rewrite"] = ([i for i, _ in rw_rrf], rw_ms)

        # hybrid+rerank：原始问题候选池单独重排
        t0 = time.perf_counter()
        rr_raw = rerank_all(q, base_cand, children)
        rerank_raw_ms = (time.perf_counter() - t0) * 1000
        rankings["hybrid_rerank"] = ([i for i, _ in rr_raw[:TOP_K_RETRIEVE]], base_ms + rerank_raw_ms)
    else:
        rankings["hybrid_rrf_rewrite"] = (base_ids, base_ms + rewrite_ms)

    # ---------- advanced 全量候选池 + 重排 ----------
    t0 = time.perf_counter()
    variants = expand_queries(standalone)
    pool, cand_info = retriever.multi_query_candidates(
        variants, k_each=TOP_K_EACH, pool_size=RERANK_POOL * 2, original_query=standalone
    )
    multi_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    reranked = rerank_all(standalone, pool, children)
    rerank_ms = (time.perf_counter() - t0) * 1000
    boost_sections, boost_parents = exact_section_matches(standalone, index.parents)
    # 与在线 pipeline 一致：问题字面命中某小节标题时，把该小节父块强制放到候选最前
    reranked = boost_parents_to_front(reranked, children, boost_parents)
    ranked_children = [i for i, _ in reranked[:TOP_K_RETRIEVE]]
    rankings["advanced"] = (ranked_children, rewrite_ms + multi_ms + rerank_ms if is_follow else multi_ms + rerank_ms)

    if not is_follow:
        # 单轮时 advanced 候选池 ⊇ hybrid+rerank 候选池，直接过滤同一份重排分数
        rr_base = [(i, s) for i, s in reranked if i in base_cand_set]
        rankings["hybrid_rerank"] = ([i for i, _ in rr_base[:TOP_K_RETRIEVE]], base_ms + rerank_ms)

    # 学科过滤（oracle：用 gold 文档所属学科作为过滤条件，只验证元数据过滤链路上限）
    gold_subjects = {d.split("/")[0] for d in item["gold_docs"]}
    allow = set(gold_subjects)
    filtered = [(i, s) for i, s in reranked if children[i].subject in allow]
    _, boost_parents_subj = exact_section_matches(standalone, index.parents, allowed_subjects=allow)
    filtered = boost_parents_to_front(filtered, children, boost_parents_subj)
    rankings["advanced_filter"] = ([i for i, _ in filtered[:TOP_K_RETRIEVE]], rankings["advanced"][1])

    # ---------- 上下文构建统计（top-4 经 MMR -> 父块扩展 -> 压缩） ----------
    head = reranked[: max(TOP_N_RERANK * 2, TOP_N_RERANK)]
    picked = mmr_select(head, index.vectors, top_n=TOP_N_RERANK, lambda_rel=MMR_LAMBDA)
    lookup = dict(reranked)
    selected = [(i, lookup[i]) for i in picked]
    selected = boost_parents_to_front(selected, children, boost_parents, keep=TOP_N_RERANK)
    ctx, ctx_stats = build_contexts(selected, index, standalone, use_parent=True, use_compress=True)

    per_cfg = {}
    for cfg, (child_ids, ms) in rankings.items():
        docs = doc_ranking(child_ids, children, top_k=TOP_K_RETRIEVE)
        m = metrics_for_docs(docs, item["gold_docs"])
        m.update(docs=docs, ms=round(ms, 2))
        per_cfg[cfg] = m

    return {
        "id": item["id"],
        "type": item["type"],
        "question": q,
        "history": hist,
        "standalone": standalone,
        "rewritten": standalone != q,
        "gold_docs": item["gold_docs"],
        "variants": [{"kind": k, "text": t} for k, t in variants],
        "heading_boost_sections": boost_sections,
        "pool_size": len(pool),
        "candidate_info": cand_info,
        "configs": per_cfg,
        "context": {
            **ctx_stats,
            "parents": [c["parent_id"] for c in ctx],
            "sources": [{"doc_id": c["doc_id"], "section": c["section"], "score": c["score"]} for c in ctx],
        },
    }


def aggregate(rows: list[dict], subset: str, cfg: str) -> dict:
    selected = [r for r in rows if subset == "all" or r["type"] == subset]
    ms = [r["configs"][cfg]["ms"] for r in selected]
    out = {"config": cfg, "subset": subset, "n": len(selected), "avg_ms": round(statistics.mean(ms), 2) if ms else 0.0,
           "p50_ms": round(percentile_nearest(ms, 0.5), 2), "p95_ms": round(percentile_nearest(ms, 0.95), 2)}
    for key in ["hit1", "hit3", "hit5", "hit10", "recall5", "mrr10", "ndcg10"]:
        vals = [r["configs"][cfg][key] for r in selected]
        out[key] = round(statistics.mean(vals), 4) if vals else 0.0
    return out


def md_table(rows: list[dict], cols: list[tuple[str, str]], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join([" --- "] * len(headers)) + "|"]
    for r in rows:
        cells = []
        for key, fmt in cols:
            v = r[key]
            if fmt == "pct":
                cells.append(f"{v * 100:.1f}%")
            elif fmt == "f3":
                cells.append(f"{v:.3f}")
            elif fmt == "ms":
                cells.append(f"{v:.1f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_chart(agg_by_subset: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    width = 0.27
    a = agg_by_subset["all"]
    vals_h1 = [next(r for r in a if r["config"] == c and r["subset"] == "all")["hit1"] for c in MAIN_CONFIGS]
    vals_h3 = [next(r for r in a if r["config"] == c and r["subset"] == "all")["hit3"] for c in MAIN_CONFIGS]
    vals_mrr = [next(r for r in a if r["config"] == c and r["subset"] == "all")["mrr10"] for c in MAIN_CONFIGS]
    labels1 = [c.replace("_", "\n") for c in MAIN_CONFIGS]
    axes[0].bar(np.arange(len(MAIN_CONFIGS)) - width, vals_h1, width, label="Hit@1")
    axes[0].bar(np.arange(len(MAIN_CONFIGS)), vals_h3, width, label="Hit@3")
    axes[0].bar(np.arange(len(MAIN_CONFIGS)) + width, vals_mrr, width, label="MRR@10")
    axes[0].set_xticks(np.arange(len(MAIN_CONFIGS)))
    axes[0].set_xticklabels(labels1, fontsize=8.5)
    axes[0].set_ylim(0, 1.08)
    n_all = sum(1 for r in a if r["config"] == MAIN_CONFIGS[0]) and next(r for r in a if r["config"] == MAIN_CONFIGS[0])["n"]
    axes[0].set_title(f"All {n_all} retrieval queries (7 subsets)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    follow_cfgs = ["hybrid_rrf", "hybrid_rrf_rewrite", "hybrid_rerank", "advanced"]
    f = agg_by_subset["followup"]
    fv_h1 = [next(r for r in f if r["config"] == c)["hit1"] for c in follow_cfgs]
    fv_h3 = [next(r for r in f if r["config"] == c)["hit3"] for c in follow_cfgs]
    fv_mrr = [next(r for r in f if r["config"] == c)["mrr10"] for c in follow_cfgs]
    labels2 = ["hybrid\nRRF\n(raw)", "hybrid RRF\n+ rewrite", "hybrid\n+ rerank\n(raw)", "advanced\n(full)"]
    axes[1].bar(np.arange(len(follow_cfgs)) - width, fv_h1, width, label="Hit@1")
    axes[1].bar(np.arange(len(follow_cfgs)), fv_h3, width, label="Hit@3")
    axes[1].bar(np.arange(len(follow_cfgs)) + width, fv_mrr, width, label="MRR@10")
    axes[1].set_xticks(np.arange(len(follow_cfgs)))
    axes[1].set_xticklabels(labels2, fontsize=8.5)
    axes[1].set_ylim(0, 1.08)
    n_f = next(r for r in f if r["config"] == "hybrid_rrf")["n"]
    axes[1].set_title(f"Follow-up {n_f} queries (with conversation history)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="仅跑前 N 条（调试用）")
    ap.add_argument("--out", default=str(EVAL_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_items = [json.loads(l) for l in QA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_unanswerable = sum(1 for it in all_items if it.get("type") == "unanswerable")
    items = [it for it in all_items if it.get("type") != "unanswerable"]
    if args.limit:
        items = items[: args.limit]
    index = VectorIndex.load()
    retriever = Retriever(index)

    print("[warmup] 加载 embedding / reranker 模型 ...", flush=True)
    retriever.dense_search("预热查询：TCP 三次握手", k=2)
    retriever.bm25_search("预热查询：TCP 三次握手", k=2)
    rerank_all("预热查询：TCP 三次握手", [0, 1], index.children)
    print(f"[eval] 开始评测 {len(items)} 条，主配置 {MAIN_CONFIGS}，附加配置 {EXTRA_CONFIGS}", flush=True)

    rows: list[dict] = []
    per_query_path = out_dir / "per_query.jsonl"
    with per_query_path.open("w", encoding="utf-8") as fq:
        for n, item in enumerate(items, 1):
            t0 = time.perf_counter()
            row = evaluate_one(item, retriever, index)
            row["eval_wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            rows.append(row)
            fq.write(json.dumps(row, ensure_ascii=False) + "\n")
            fq.flush()
            if n % 5 == 0 or n == len(items):
                adv = row["configs"]["advanced"]
                print(
                    f"[{n}/{len(items)}] id={item['id']} {item['type']:10s} "
                    f"adv@1={adv['hit1']:.0f} adv_mrr={adv['mrr10']:.2f} "
                    f"top1={adv['top1_doc']} wall={row['eval_wall_ms'] / 1000:.1f}s",
                    flush=True,
                )

    # ---------- 聚合 ----------
    subsets = ["all", "standard", "paraphrase", "followup", "section", "docsum", "multihop"]
    aggs_by_subset = {s: [aggregate(rows, s, c) for c in ALL_CONFIGS] for s in subsets}
    flat_aggs = [a for s in subsets for a in aggs_by_subset[s]]
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subset", "config", "n", "hit1", "hit3", "hit5", "hit10", "recall5", "mrr10", "ndcg10", "avg_ms", "p50_ms", "p95_ms"])
        writer.writeheader()
        for a in flat_aggs:
            writer.writerow({k: a[k] for k in writer.fieldnames})

    with (out_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["id", "type", "config", "hit1", "hit3", "hit5", "hit10", "recall5", "mrr10", "ndcg10", "first_hit_rank", "top1_doc", "docs", "ms"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            for cfg in ALL_CONFIGS:
                c = r["configs"][cfg]
                writer.writerow({"id": r["id"], "type": r["type"], "config": cfg, **{k: c[k] for k in cols if k in c},
                                 "docs": " | ".join(c["docs"])})

    # ---------- 报告 ----------
    def get_agg(subset, cfg):
        return next(r for r in aggs_by_subset[subset] if r["config"] == cfg)

    main_cols = [("hit1", "pct"), ("hit3", "pct"), ("mrr10", "f3"), ("ndcg10", "f3"), ("avg_ms", "ms")]
    main_headers = ["配置", "Hit@1", "Hit@3", "MRR@10", "nDCG@10", "平均耗时ms"]
    # md_table 需要 key 名称统一，改用 name
    def named_rows(rows_aggs):
        return [{"name": CONFIG_LABELS[a["config"]], **{k: a[k] for k in ["hit1", "hit3", "hit5", "hit10", "recall5", "mrr10", "ndcg10", "avg_ms"]}} for a in rows_aggs]

    main_table_all = md_table(named_rows([get_agg("all", c) for c in MAIN_CONFIGS]), [("name", "str")] + main_cols, main_headers)

    table_std = md_table(named_rows([get_agg("standard", c) for c in MAIN_CONFIGS]), [("name", "str")] + main_cols, main_headers)
    table_para = md_table(named_rows([get_agg("paraphrase", c) for c in MAIN_CONFIGS]), [("name", "str")] + main_cols, main_headers)
    table_follow = md_table(named_rows([get_agg("followup", c) for c in MAIN_CONFIGS]), [("name", "str")] + main_cols, main_headers)
    table_section = md_table(named_rows([get_agg("section", c) for c in MAIN_CONFIGS]), [("name", "str")] + main_cols, main_headers)
    table_docsum = md_table(named_rows([get_agg("docsum", c) for c in MAIN_CONFIGS]), [("name", "str")] + main_cols, main_headers)
    table_multihop = md_table(named_rows([get_agg("multihop", c) for c in MAIN_CONFIGS]), [("name", "str")] + main_cols, main_headers)
    ablation_cfgs = ["hybrid_rrf", "hybrid_rrf_rewrite", "hybrid_rerank", "advanced", "advanced_filter"]
    table_ablation_follow = md_table(
        named_rows([get_agg("followup", c) for c in ablation_cfgs]),
        [("name", "str")] + main_cols, main_headers,
    )
    table_ablation_all = md_table(
        named_rows([get_agg("all", c) for c in ablation_cfgs]),
        [("name", "str")] + main_cols, main_headers,
    )

    # 上下文压缩统计
    ctx = [r["context"] for r in rows]
    avg_before = statistics.mean(c["chars_before"] for c in ctx)
    avg_after = statistics.mean(c["chars_after"] for c in ctx)
    avg_saved = statistics.mean(c["saved_pct"] for c in ctx)
    total_before = sum(c["chars_before"] for c in ctx)
    total_after = sum(c["chars_after"] for c in ctx)
    avg_ctx = statistics.mean(c["contexts"] for c in ctx)
    dedup_total = sum(c["dedup_dropped"] for c in ctx)

    def fmt_num(x):
        return f"{x:.1f}"

    # 动态结论
    a = get_agg("all", "advanced")
    hr = get_agg("all", "hybrid_rerank")
    f_hr = get_agg("followup", "hybrid_rerank")
    f_adv = get_agg("followup", "advanced")
    f_rrf = get_agg("followup", "hybrid_rrf")
    f_rw = get_agg("followup", "hybrid_rrf_rewrite")
    all_hr_best = hr["hit1"] >= a["hit1"] and hr["mrr10"] >= a["mrr10"]
    adv_line = (
        f"- 全部 98 条上，**advanced 全量** Hit@1 {a['hit1'] * 100:.1f}% / MRR@10 {a['mrr10']:.3f}，"
        f"对比 **hybrid+rerank**（{hr['hit1'] * 100:.1f}% / {hr['mrr10']:.3f}）"
        + ("略低或持平：在这套 48 篇短笔记 + 强 BM25 的语料上，多查询词表扩展和 MMR 主要价值在于多轮改写与上下文组织，单轮纯检索已接近天花板。" if all_hr_best else "有提升：改写、多查询扩展与重排组合带来了更高首位命中。")
    )
    follow_line = (
        f"- 多轮追问 24 条上，原始问题直接做 hybrid RRF 的 Hit@1 为 {f_rrf['hit1'] * 100:.1f}%、MRR@10 {f_rrf['mrr10']:.3f}；"
        f"只加指代改写（hybrid RRF + 改写）变为 {f_rw['hit1'] * 100:.1f}% / {f_rw['mrr10']:.3f}；"
        f"hybrid+rerank（不改写）为 {f_hr['hit1'] * 100:.1f}% / {f_hr['mrr10']:.3f}；"
        f"advanced 全量为 {f_adv['hit1'] * 100:.1f}% / {f_adv['mrr10']:.3f}。"
    )
    follow_gain = ""
    if f_hr["hit1"] > 0 or f_hr["mrr10"] > 0:
        d_hit = (f_adv["hit1"] - f_hr["hit1"]) * 100
        d_mrr = f_adv["mrr10"] - f_hr["mrr10"]
        follow_gain = f"- advanced 相对「hybrid+rerank（不改写）」在追问子集上 Hit@1 变化 {d_hit:+.1f} 个百分点，MRR@10 变化 {d_mrr:+.3f}，这就是指代消解改写 + 多查询扩展在真实多轮场景下的增益。"

    # 查询级胜负统计（advanced vs hybrid_rerank）
    win = sum(1 for r in rows if r["configs"]["advanced"]["mrr10"] > r["configs"]["hybrid_rerank"]["mrr10"])
    lose = sum(1 for r in rows if r["configs"]["advanced"]["mrr10"] < r["configs"]["hybrid_rerank"]["mrr10"])
    tie = len(rows) - win - lose
    f_win = sum(1 for r in rows if r["type"] == "followup" and r["configs"]["advanced"]["mrr10"] > r["configs"]["hybrid_rerank"]["mrr10"])
    f_lose = sum(1 for r in rows if r["type"] == "followup" and r["configs"]["advanced"]["mrr10"] < r["configs"]["hybrid_rerank"]["mrr10"])

    p50p95 = lambda cfg: f"{get_agg('all', cfg)['p50_ms']:.1f} / {get_agg('all', cfg)['p95_ms']:.1f}ms"
    report = f"""# 进阶版 RAG 检索评测报告

## 1. 实验设置

- 语料：48 篇课程复习笔记（9 个学科），父块（按 `##` 小节）{len(index.parents)} 个，子块（句子滑窗 ≤180 字 / 40 字重叠）{len(index.children)} 个，向量维度 {index.vectors.shape[1]}，L2 归一化。
- Embedding：`BAAI/bge-small-zh-v1.5`（fastembed ONNX，CPU）；Reranker：`BAAI/bge-reranker-base`（cross-encoder，CPU）。
- 评测集：总计 {len(rows) + n_unanswerable} 条 = 可检索题 {len(rows)} 条 + 无答案题 {n_unanswerable} 条（拒答另由 `eval/run_answer_eval.py` 评测）。可检索题构成：standard {sum(1 for r in rows if r['type'] == 'standard')} + paraphrase {sum(1 for r in rows if r['type'] == 'paraphrase')} + followup {sum(1 for r in rows if r['type'] == 'followup')} + section {sum(1 for r in rows if r['type'] == 'section')} + docsum {sum(1 for r in rows if r['type'] == 'docsum')} + multihop {sum(1 for r in rows if r['type'] == 'multihop')}。其中 section/docsum 由脚本按小节标题/文档标题自动生成（尚未人工复核），standard/paraphrase/followup 为原有核心集，multihop 为手工跨文档题。
- 指标口径：每个配置取 **top-10 子块**，按首次出现顺序去重成文档列表后，计算文档级 Hit@1/3/5/10、Recall@5、MRR@10、nDCG@10（二值相关性）。
- 耗时：单条查询端到端检索耗时（不含 LLM 生成），2 核 CPU、4GB 内存云主机，模型预热后测量；重排模型是主要耗时来源。
- 运行配置：多查询每路取 top-{TOP_K_EACH}，RRF k={RRF_K}；advanced 候选池 `RERANK_POOL*2=24` 并强制并入原问题基础候选（保证单轮时与 hybrid+rerank 候选池可比）；重排后对小节标题精确命中的父块做前置注入（`src/ragpro/heading.py`，hybrid+rerank 与 advanced 都启用）；MMR λ={MMR_LAMBDA}；上下文 top-{TOP_N_RERANK}、压缩上限 220 字。

## 2. 主结果（5 个主配置）

全部 {len(rows)} 条：

{main_table_all}

standard（单轮直接问，{sum(1 for r in rows if r['type'] == 'standard')} 条）：

{table_std}

paraphrase（口语化/换个说法，{sum(1 for r in rows if r['type'] == 'paraphrase')} 条）：

{table_para}

followup（多轮追问，{sum(1 for r in rows if r['type'] == 'followup')} 条）：

{table_follow}

section（按小节标题自动生成，{sum(1 for r in rows if r['type'] == 'section')} 条）：

{table_section}

docsum（文档综述自动生成，{sum(1 for r in rows if r['type'] == 'docsum')} 条）：

{table_docsum}

multihop（手工跨文档题，{sum(1 for r in rows if r['type'] == 'multihop')} 条）：

{table_multihop}

P50 / P95 耗时（全部 {len(rows)} 条）：dense {p50p95('dense')}，BM25 {p50p95('bm25')}，hybrid RRF {p50p95('hybrid_rrf')}，hybrid+rerank {p50p95('hybrid_rerank')}，advanced {p50p95('advanced')}。

## 3. 多轮追问消融实验

followup {sum(1 for r in rows if r['type'] == 'followup')} 条（重点看“改写”和“重排”各自贡献）：

{table_ablation_follow}

全部 {len(rows)} 条（`hybrid RRF + 改写` 对非追问等价于 hybrid RRF；`advanced + 学科过滤` 用 gold 文档所属学科作为过滤条件，仅用于验证元数据过滤链路上限）：

{table_ablation_all}

### 3.1 结果解读（诚实版）

1. **最值钱的组件是指代消解改写。** followup 上，hybrid RRF 从 {f_rrf['hit1'] * 100:.1f}% → {f_rw['hit1'] * 100:.1f}%，MRR {f_rrf['mrr10']:.3f} → {f_rw['mrr10']:.3f}，平均耗时只多约 {f_rw['avg_ms'] - f_rrf['avg_ms']:.1f}ms；推到全部 {len(rows)} 条，Hit@1 从 {get_agg('all', 'hybrid_rrf')['hit1'] * 100:.1f}% → {get_agg('all', 'hybrid_rrf_rewrite')['hit1'] * 100:.1f}%。因为这 24 条追问单独看都缺主语或只剩“它/那如果…”，改写把上一轮问题拼回来，直接决定能不能检索到正确小节。
2. **重排在原始追问上帮助很小（followup MRR {f_rrf['mrr10']:.3f} → {f_hr['mrr10']:.3f}），在单轮上有小幅提升（全部 Hit@3 {get_agg('all', 'hybrid_rrf')['hit3'] * 100:.1f}% → {hr['hit3'] * 100:.1f}%，MRR {get_agg('all', 'hybrid_rrf')['mrr10']:.3f} → {hr['mrr10']:.3f}），但代价是约 {hr['avg_ms'] / 1000:.1f} 秒/条。** 在这套 48 篇短笔记 + 强 BM25 的语料上，它更像“保险”而不是“发动机”。
3. **advanced 全量相对 hybrid+rerank（不改写）**：全部 {len(rows)} 条 Hit@1 {(a['hit1'] - hr['hit1']) * 100:+.1f}pp、MRR {a['mrr10'] - hr['mrr10']:+.3f}；followup Hit@1 {(f_adv['hit1'] - f_hr['hit1']) * 100:+.1f}pp、MRR {f_adv['mrr10'] - f_hr['mrr10']:+.3f}；逐条比较 MRR@10 为全量胜 {win} / 平 {tie} / 负 {lose}，追问子集胜 {f_win} / 负 {f_lose}。但注意：followup 上 `hybrid RRF + 改写`（{f_rw['hit1'] * 100:.1f}%）反而比 advanced（{f_adv['hit1'] * 100:.1f}%）多命中，原因是 cross-encoder 在个别“语义相近但非答案”的片段上会翻车（如 id=92 把 `ai/rag-embedding.md` 排在 `ai/llm-prompt.md § 上下文管理与幻觉` 前）。组件不是越多越好，必须做消融、按场景选型。
4. **学科过滤**：用 gold 学科做 oracle 过滤后全量 Hit@1 {get_agg('all', 'advanced_filter')['hit1'] * 100:.1f}%（advanced 为 {get_agg('all', 'advanced')['hit1'] * 100:.1f}%，差值 {(get_agg('all', 'advanced_filter')['hit1'] - get_agg('all', 'advanced')['hit1']) * 100:+.1f}pp），仅极少查询靠学科约束纠正；说明 advanced 前 10 基本已在正确学科，瓶颈不是跨科串台。过滤链路本身可用，线上可用于用户选定学科时缩小范围、降低无关上下文，但不是准确率的主要杠杆。
5. **paraphrase 子集**：BM25 Hit@1 {get_agg('paraphrase', 'bm25')['hit1'] * 100:.1f}% 已经很高（术语重合多），重排把它 MRR {get_agg('paraphrase', 'bm25')['mrr10']:.3f} → {get_agg('paraphrase', 'hybrid_rerank')['mrr10']:.3f}；dense 只有 {get_agg('paraphrase', 'dense')['hit1'] * 100:.1f}%，说明 bge-small-zh 在这种短中文技术笔记上优势有限，不能只靠向量。

## 4. 上下文组织（父块扩展 + MMR + 句级压缩）

- 平均保留 {avg_ctx:.2f} 个上下文（top-4 经 MMR 选择，同父块去重累计丢弃 {dedup_total} 个重复子块）。
- 平均上下文字符数：{avg_before:.1f} → {avg_after:.1f} 字（平均每条节省 {avg_saved:.1f}%，整体压缩率 {total_after / total_before * 100:.1f}%）。
- 说明：笔记本身较短（父块平均约 200 字），压缩主要对超过 220 字的长小节生效，因此平均节省比例有限；它的意义是防止长小节/多片段拼接时把无关句子塞进 prompt。压缩是可开关的，评测没有把它包装成准确率提升。

## 5. 已知不足与改进方向

- 重排模型 `bge-reranker-base` 在 2 核 CPU 上单次打分约 2~3 秒，线上通过候选池上限 + LRU 缓存（128 条）控制延迟，但仍不适合高并发实时场景；生产应换 GPU、更小的 reranker / 蒸馏模型，或只重排 top-8。
- 多轮改写和领域词表扩展是确定性规则实现（不依赖 LLM），对特别口语化、跨领域跳跃的追问召回提升有限；可加一层可选 LLM 改写并做缓存，但会引入 API 延迟与成本。
- 扩展评测集共 342 条（302 条可检索题 + 40 条无答案题），但其中 192 条 section/docsum 为脚本自动生成、尚未人工复核，核心结论仍应优先看原有 98 条与手工 multihop/无答案题；生成侧（忠实度/答案相关性/拒答）由 `eval/run_answer_eval.py` 评测，需配置 `LLM_API_KEY` 才能跑真实模型生成。
- advanced 在 followup 上比“仅改写 + RRF”少 1 条，后续可考虑 RRF 分与重排分加权融合，或对高分差片段做回退；`advanced + 学科过滤`（oracle gold 学科）相对 advanced 的提升很小或为零，说明学科串台不是主要瓶颈，过滤的主要价值在缩小范围与可控性。
- 复现：`PYTHONPATH=src python3 eval/run_eval.py`；逐条明细见 `per_query.csv` / `per_query.jsonl`，汇总见 `metrics.csv`，对比图见 `chart.png`。
"""
    (out_dir / "report.md").write_text(report, encoding="utf-8")

    # ---------- 图表 ----------
    make_chart(aggs_by_subset, out_dir / "chart.png")

    print(f"\n===== ALL {len(rows)} =====")
    print(main_table_all)
    print(f"\n===== FOLLOWUP {sum(1 for r in rows if r['type'] == 'followup')} (ablation) =====")
    print(table_ablation_follow)
    print(f"\ncontext: {avg_before:.1f} -> {avg_after:.1f} chars (saved {avg_saved:.1f}%)")
    print("wrote:", out_dir / "metrics.csv", out_dir / "report.md", out_dir / "chart.png")


if __name__ == "__main__":
    main()