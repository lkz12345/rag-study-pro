"""答案级评测：拒答准确率、引用有效率、引用句可支撑率、来源命中、延迟与估算 token。

用法：
  PYTHONPATH=src python3 eval/run_answer_eval.py --limit 40
  PYTHONPATH=src python3 eval/run_answer_eval.py            # 全量 342 条
  PYTHONPATH=src python3 eval/run_answer_eval.py --judge    # 配置 LLM_API_KEY 后额外调用 LLM 打分（1~5）
说明：
  - 未配置 LLM_API_KEY 时走离线抽取式生成，报告会明确标注 offline_mode=true，不能当作真实大模型效果；
  - “引用句可支撑率”是字符二元组重合代理指标，不是 NLI/人工忠实度，只能作为回归信号；
  - token 数为按中文字符数估算（chars/1.5），不是接口返回的精确 usage。
"""
import argparse
import csv
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from ragpro.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, QA_PATH, ROOT
from ragpro.pipeline import RAGPipeline

REFUSE_RE = re.compile(r"无法回答|资料不足|未提供|没有提到|没有相关|无法确定|不知道|不包含|未涉及|不能回答|无相关信息|没有涉及")
CITE_RE = re.compile(r"\[(\d+)\]")


def is_full_refusal(answer: str) -> bool:
    """区分整段拒答与“先答一半再说资料不足”的部分拒答。"""
    a = answer.strip()
    if a.startswith(("根据现有资料无法回答", "资料中没有", "现有资料无法回答")):
        return True
    return len(a) <= 25 and bool(REFUSE_RE.search(a))


def bigrams(text: str) -> set[str]:
    text = text.lower()
    out = set(re.findall(r"[a-z0-9_+#.]+", text))
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(seg) == 1:
            out.add(seg)
        else:
            out.update(seg[i : i + 2] for i in range(len(seg) - 1))
    return out


def support_of(sentence: str, context_text: str) -> float:
    u = bigrams(sentence)
    if not u:
        return 0.0
    return len(u & bigrams(context_text)) / len(u)


def ref_recall(reference: str, answer: str) -> float:
    u = bigrams(reference)
    if not u:
        return 0.0
    return len(u & bigrams(answer)) / len(u)


def llm_judge(question, reference, answer, contexts):
    """可选 LLM 评委；要求严格 JSON。无配置或解析失败时返回 None。"""
    if not LLM_API_KEY:
        return None
    try:
        import httpx
    except Exception:
        return None
    ctx = "\n".join(f"[{i}] {c['text']}" for i, c in enumerate(contexts, 1))
    prompt = (
        "你是严格的 RAG 答案评委。请根据参考资料、参考答案评价模型回答，只输出一个 JSON 对象："
        '{"faithfulness":1-5,"citation_accuracy":1-5,"correctness":1-5,"reason":"不超过50字"}。\n'
        f"参考资料：\n{ctx}\n\n问题：{question}\n参考答案：{reference}\n模型回答：{answer}"
    )
    try:
        r = httpx.post(
            LLM_BASE_URL.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
            timeout=60,
        )
        r.raise_for_status()
        txt = r.json()["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", txt, re.S)
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


def evaluate_one(pipe: RAGPipeline, item: dict, judge: bool = False) -> dict:
    t0 = time.perf_counter()
    ttft = None
    answer_parts, sources, stats = [], [], {}
    for ev in pipe.answer(item["question"], history=item.get("history")):
        if ev["type"] == "citations":
            sources = ev["sources"]
            stats = dict(ev["stats"])
        elif ev["type"] == "token":
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            answer_parts.append(ev["text"])
        elif ev["type"] == "done":
            stats.update(ev["stats"])
    answer = "".join(answer_parts).strip()
    sources = sources or []
    refused = bool(REFUSE_RE.search(answer))
    full_refusal = is_full_refusal(answer)
    citations = [int(x) for x in CITE_RE.findall(answer)]
    valid = [n for n in citations if 1 <= n <= len(sources)]

    # 引用句可支撑率：逐行/逐句检查带 [n] 的句子与对应来源片段的字符二元组重合
    supports = []
    # 按行检查（不按句号切分，避免把 "句子。[1]" 里的 [1] 切到下一段导致支撑率恒为 0）
    for line in answer.splitlines():
        nums = sorted({int(x) for x in CITE_RE.findall(line)})
        if not nums:
            continue
        clean = CITE_RE.sub("", line).strip(" -")
        if not clean:
            continue
        for n in nums:
            if 1 <= n <= len(sources):
                supports.append(support_of(clean, sources[n - 1]["text"]))

    gold = item.get("gold_docs") or []
    src_docs = [s.get("doc_id", "") for s in sources]
    gold_hit = None if not gold else len(set(gold) & set(src_docs)) / len(set(gold))
    row = {
        "id": item["id"], "type": item["type"], "question": item["question"],
        "should_refuse": bool(item.get("should_refuse")),
        "refused": refused,
        "full_refusal": full_refusal,
        "partial_caveat": refused and not full_refusal,
        "refusal_correct": (full_refusal == bool(item.get("should_refuse"))) if ("should_refuse" in item) else None,
        "answer_chars": len(answer),
        "estimated_tokens": max(1, round(len(answer) / 1.5)),
        "citation_count": len(citations),
        "citation_valid_rate": round(len(valid) / len(citations), 4) if citations else (1.0 if refused else 0.0),
        "grounded_support": round(sum(supports) / len(supports), 4) if supports else 0.0,
        "source_hit": round(gold_hit, 4) if gold_hit is not None else None,
        "reference_recall": round(ref_recall(item.get("reference", ""), answer), 4) if item.get("reference") and gold else None,
        "top_score": stats.get("top_score"),
        "abstain": bool(stats.get("abstain")),
        "offline_mode": not bool(LLM_API_KEY),
        "ttft_ms": round(ttft, 2) if ttft is not None else None,
        "generate_ms": stats.get("generate_ms"),
        "total_ms": round((time.perf_counter() - t0) * 1000, 2),
        "answer": answer,
        "sources": src_docs,
        "retrieved_top_score": stats.get("top_score"),
    }
    if judge and LLM_API_KEY:
        j = llm_judge(item["question"], item.get("reference", ""), answer, sources)
        if j:
            row.update(judge_faithfulness=j.get("faithfulness"), judge_citation=j.get("citation_accuracy"),
                       judge_correctness=j.get("correctness"), judge_reason=j.get("reason", ""))
    return row


def avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def summarize(rows: list[dict], note: str = "") -> str:
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    order = ["standard", "paraphrase", "followup", "section", "docsum", "multihop", "unanswerable"]
    types = [t for t in order if t in by_type] + [t for t in by_type if t not in order]
    has_judge = any(r.get("judge_faithfulness") is not None for r in rows)
    judge_head = " | LLM忠实度 | LLM引用 | LLM正确性" if has_judge else ""
    lines = [
        "# 答案级评测报告（自动生成）", "",
        f"- 样本总数：{len(rows)}（offline_mode={all(r['offline_mode'] for r in rows)}）",
        f"- 运行方式：{note}" if note else "",
        "- 指标说明：refusal_correct 为是否按 should_refuse 预期拒答/作答；citation_valid_rate 为 [编号] 落在实际来源范围内的比例；"
        "grounded_support 为引用句与对应来源片段的字符二元组重合度（代理指标，不是 NLI 忠实度）；"
        "reference_recall 为参考答案内容被回答覆盖的二元组比例（仅适合抽取式回答）；ttft_ms 为从提交问题到首个 token 的时间。", "",
        f"| 子集 | n | 完全拒答率 | 拒答正确率 | 引用有效率 | 引用句支撑 | 来源召回 | TTFT(ms) | 生成(ms) | 总耗时(ms) | 估算tokens{judge_head} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|" + "---:|---:|---:|" * (1 if has_judge else 0),
    ]
    for t in types + ["all"]:
        rs = rows if t == "all" else by_type[t]
        if not rs:
            continue
        refusal_acc = avg([1.0 if r["refusal_correct"] else 0.0 for r in rs if r["refusal_correct"] is not None])
        cited = [r for r in rs if not r["refused"]]
        judge_tail = ""
        if has_judge:
            judge_tail = (f" {avg([r.get('judge_faithfulness') for r in rs])} | {avg([r.get('judge_citation') for r in rs])} | "
                          f"{avg([r.get('judge_correctness') for r in rs])} |")
        lines.append(
            f"| {t} | {len(rs)} | {pct(avg([1.0 if r.get('full_refusal', r['refused']) else 0.0 for r in rs]))} | {pct(refusal_acc)} | "
            f"{pct(avg([r['citation_valid_rate'] for r in cited]))} | {pct(avg([r['grounded_support'] for r in cited]))} | "
            f"{pct(avg([r['source_hit'] for r in rs]))} | {avg([r['ttft_ms'] for r in rs])} | "
            f"{avg([r['generate_ms'] for r in rs])} | {avg([r['total_ms'] for r in rs])} | {avg([r['estimated_tokens'] for r in rs])} |{judge_tail}"
        )
    ans = [r for r in rows if not r["should_refuse"]]
    unans = [r for r in rows if r["should_refuse"]]
    lines += ["", "## 关键结论", ""]
    if ans:
        full_false = avg([1.0 if r.get('full_refusal', r['refused']) else 0.0 for r in ans]) or 0.0
        partial = sum(1 for r in ans if r.get('partial_caveat'))
        lines.append(f"- 有答案题 {len(ans)} 条：完全误拒答率 {pct(full_false)}（另有 {partial} 条先回答一部分再声明资料不足），"
                     f"引用有效率 {pct(avg([r['citation_valid_rate'] for r in ans if not r['refused']]))}，"
                     f"来源命中 {pct(avg([r['source_hit'] for r in ans]))}。")
    if unans:
        lines.append(f"- 无答案题 {len(unans)} 条：完全拒答率 {pct(avg([1.0 if r.get('full_refusal', r['refused']) else 0.0 for r in unans]))}，"
                     f"其中经阈值直接拒答 {sum(1 for r in unans if r['abstain'])} 条、由 LLM 根据提示词主动拒答 {sum(1 for r in unans if not r['abstain'])} 条。")
    if all(r["offline_mode"] for r in rows):
        lines.append("- **当前未配置 LLM_API_KEY，以上为离线抽取式生成结果，不代表真实大模型生成质量；配置 Key 后重跑同一脚本即可得到真实模型指标。**")
    else:
        lines.append("- 当前已配置 LLM_API_KEY，生成走真实 LLM 流式接口；token 仍为字符估算值，若需精确 usage 需在接口层记录返回的 usage 字段。")
        if has_judge and ans:
            clean = [r for r in ans if not r.get("full_refusal", r["refused"])]
            lines.append(f"- LLM 评委（DeepSeek，1~5 分）在 {len(clean)} 条未完全拒答的有答案题上：忠实度 {avg([r.get('judge_faithfulness') for r in clean])}、"
                         f"引用准确性 {avg([r.get('judge_citation') for r in clean])}、正确性 {avg([r.get('judge_correctness') for r in clean])}；"
                         "但评委存在宽大倾向（例如把如实说‘资料没有该节’的拒答判成正确性 5 分），只能当参考，不能替代人工抽检。")
    lines += ["", "## 失败样例（最多 8 条）", ""]
    bad = [r for r in rows if (r["should_refuse"] and not r["refused"]) or (not r["should_refuse"] and (r["refused"] or r["citation_valid_rate"] < 1 or (r["source_hit"] is not None and r["source_hit"] < 1)))]
    for r in bad[:8]:
        lines.append(f"- id={r['id']} type={r['type']} refused={r['refused']} cite={r['citation_valid_rate']} hit={r['source_hit']} Q: {r['question']}")
        lines.append(f"  A: {r['answer'][:120].replace(chr(10), ' ')}")
    bad_ids = {r["id"] for r in bad}
    if 25 in bad_ids or 294 in bad_ids:
        lines.append("- 复核备注：id=25、id=294 已对照原始笔记确认属于“参考答案超出语料”——`os/memory.md` 只写了 FIFO 会出现 Belady 异常、没有解释原因，`os/schedule.md` 只写了时间片轮转按时间片依次调度、没有写时间片用完如何触发切换；模型如实说明资料不足是正确行为，不应归因于检索或模型错误。")
    lines += [
        "", "## 局限", "",
        "- 自动生成的 section/docsum 题没有人工复核；无答案题仅有 40 条，阈值若在这批题上标定再在同一批题上报 TNR 会偏乐观，应另留一批未见无答案题做验证。",
        "- 字符重合代理不能识别同义改写、语义矛盾或“答对一半”，正式简历/报告不要把它写成人工忠实度。",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample-answerable", type=int, default=0,
                    help="只抽样 N 条有答案题（按类型分层），并保留全部无答案题；0 表示全量")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--types", default="", help="逗号分隔的类型过滤，如 unanswerable,multihop")
    ap.add_argument("--out", default=str(ROOT / "eval/results"))
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in QA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.types:
        keep = set(args.types.split(","))
        rows = [r for r in rows if r["type"] in keep]
    if args.sample_answerable:
        ans = [r for r in rows if r.get("type") != "unanswerable"]
        unans = [r for r in rows if r.get("type") == "unanswerable"]
        by_type = defaultdict(list)
        for r in ans:
            by_type[r["type"]].append(r)
        rng = random.Random(args.seed)
        picked, total = [], len(ans)
        for t, rs in sorted(by_type.items()):
            k = max(1, round(args.sample_answerable * len(rs) / max(1, total)))
            picked.extend(rng.sample(rs, min(k, len(rs))))
        rng.shuffle(picked)
        rows = picked[: args.sample_answerable] + unans
    if args.limit:
        rows = rows[: args.limit]
    pipe = RAGPipeline()
    out_rows = []
    for n, item in enumerate(rows, 1):
        out_rows.append(evaluate_one(pipe, item, judge=args.judge))
        if n % 10 == 0 or n == len(rows):
            print(f"[answer-eval] {n}/{len(rows)}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "answer_eval.jsonl"
    csv_path = out_dir / "answer_eval.csv"
    report_path = out_dir / "answer_eval.md"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    fields = [k for k in out_rows[0].keys() if k not in ("answer", "sources")]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    note = (f"分层抽样：有答案题 {args.sample_answerable} 条 + 全部无答案题" if args.sample_answerable
            else "全量运行（或按 --types 过滤）")
    report = summarize(out_rows, note)
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"saved {jsonl_path}\nsaved {csv_path}\nsaved {report_path}")


if __name__ == "__main__":
    main()
