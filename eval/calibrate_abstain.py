"""在无答案题与抽样有答案题上采集 rerank top_score，比较若干拒答阈值的 TPR/TNR。

用法：PYTHONPATH=src python3 eval/calibrate_abstain.py --answerable-sample 80
输出：eval/results/abstain_scores.jsonl，并打印阈值候选表（不修改配置）。
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ragpro.config import QA_PATH, ROOT
from ragpro.pipeline import RAGPipeline


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answerable-sample", type=int, default=80)
    ap.add_argument("--unanswerable-sample", type=int, default=0, help="0 表示全部")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = [json.loads(l) for l in QA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    unans = [r for r in rows if r.get("type") == "unanswerable"]
    ans = [r for r in rows if r.get("type") != "unanswerable"]
    if args.unanswerable_sample:
        unans = random.Random(args.seed).sample(unans, min(args.unanswerable_sample, len(unans)))
    # 有答案题按类型分层抽样，确保覆盖 section/docsum/multihop/followup 等
    by_type = defaultdict(list)
    for r in ans:
        by_type[r["type"]].append(r)
    rng = random.Random(args.seed)
    picked, total = [], len(ans)
    for t, rs in sorted(by_type.items()):
        k = max(1, round(args.answerable_sample * len(rs) / total))
        picked.extend(rng.sample(rs, min(k, len(rs))))
    ans = picked[: args.answerable_sample]

    pipe = RAGPipeline()
    out = []
    for kind, group in (("answerable", ans), ("unanswerable", unans)):
        for n, r in enumerate(group, 1):
            contexts, stats = pipe.retrieve(r["question"], history=r.get("history"))
            out.append({
                "id": r["id"], "type": r["type"], "kind": kind,
                "question": r["question"], "top_score": stats.get("top_score", 0.0),
            })
            if n % 10 == 0:
                print(f"[{kind}] {n}/{len(group)}", flush=True)

    out_path = ROOT / "eval/results/abstain_scores.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")

    pos = [x["top_score"] for x in out if x["kind"] == "answerable"]
    neg = [x["top_score"] for x in out if x["kind"] == "unanswerable"]
    print(f"answerable n={len(pos)} quantiles 05/10/25/50: "
          f"{quantile(pos,.05):.3f}/{quantile(pos,.10):.3f}/{quantile(pos,.25):.3f}/{quantile(pos,.50):.3f}")
    print(f"unanswerable n={len(neg)} quantiles 50/75/90/95: "
          f"{quantile(neg,.50):.3f}/{quantile(neg,.75):.3f}/{quantile(neg,.90):.3f}/{quantile(neg,.95):.3f}")
    print("\nthreshold | answerable_pass(TPR) | unanswerable_refuse(TNR) | balanced_acc | false_refusal")
    best = None
    for i in range(1, 100):
        th = i / 100
        tpr = sum(s >= th for s in pos) / max(1, len(pos))
        tnr = sum(s < th for s in neg) / max(1, len(neg))
        ba = (tpr + tnr) / 2
        if best is None or ba > best[0]:
            best = (ba, th, tpr, tnr)
        if i % 5 == 0:
            print(f"{th:.2f} | {tpr:.3f} | {tnr:.3f} | {ba:.3f} | {1-tpr:.3f}")
    print(f"\nbest balanced_acc={best[0]:.3f} threshold={best[1]:.2f} TPR={best[2]:.3f} TNR={best[3]:.3f}")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
