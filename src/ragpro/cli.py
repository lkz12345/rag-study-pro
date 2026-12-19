"""命令行入口：ingest 增量建索引，ask 单轮/多轮问答。"""
import argparse
import sys

from .pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="进阶版课程资料 RAG 问答助手 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="建立/增量更新索引")
    p_ing.add_argument("--full", action="store_true", help="忽略 manifest，全量重建索引")

    p_ask = sub.add_parser("ask", help="提问；不填问题进入多轮交互模式")
    p_ask.add_argument("question", nargs="?", help="问题")
    p_ask.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_ask.add_argument("--no-rerank", action="store_true", help="关闭 cross-encoder 重排")
    p_ask.add_argument("--no-rewrite", action="store_true", help="关闭多轮指代消解改写")
    p_ask.add_argument("--no-multi-query", action="store_true", help="关闭多查询扩展")
    p_ask.add_argument("--no-compress", action="store_true", help="关闭上下文压缩")
    p_ask.add_argument("--no-mmr", action="store_true", help="关闭 MMR 多样性选择")
    p_ask.add_argument("--subject", default=None, help="按学科过滤：ai/db/ds/net/os/java/web/se/co")
    p_ask.add_argument("--top-n", type=int, default=4)
    p_ask.add_argument("--show-sources", action="store_true", help="打印来源与各阶段统计")

    args = parser.parse_args(argv)
    if args.cmd == "ingest":
        print("ingest:", RAGPipeline.ingest(incremental=not args.full))
        return

    pipe = RAGPipeline()

    def once(q: str, history: list[str]) -> str:
        last_standalone = q
        for ev in pipe.answer(
            q,
            history=history,
            mode=args.mode,
            subject=args.subject,
            use_rewrite=not args.no_rewrite,
            use_multi_query=not args.no_multi_query,
            use_rerank=not args.no_rerank,
            use_compress=not args.no_compress,
            use_mmr=not args.no_mmr,
            top_n=args.top_n,
        ):
            if ev["type"] == "citations":
                st = ev["stats"]
                last_standalone = st.get("standalone", q)
                if args.show_sources:
                    if st.get("rewritten"):
                        print(f"[改写] {st['standalone']}")
                    if len(st.get("variants", [])) > 1:
                        print("[多查询] " + " | ".join(f"{v['kind']}: {v['text'][:40]}" for v in st["variants"]))
                    for i, s in enumerate(ev["sources"], 1):
                        print(f"[{i}] {s['doc_id']} § {s['section']}  score={s['score']}  chars={len(s['text'])}")
                    print("-" * 60)
            elif ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "done":
                st = ev["stats"]
                print(
                    f"\n\n(改写 {st['rewrite_ms']}ms / 召回 {st['retrieve_ms']}ms / 重排 {st['rerank_ms']}ms / "
                    f"压缩 {st['compress_ms']}ms / 生成 {st['generate_ms']}ms | 候选 {st['candidates']} | "
                    f"上下文 {st.get('chars_before', 0)}→{st.get('chars_after', 0)} 字 | 缓存 {'命中' if st['cache_hit'] else '未命中'})"
                )
        return last_standalone

    if args.question:
        once(args.question, [])
        return
    print("多轮模式：输入问题回车提交（会记住上下文），输入 /reset 清空对话，Ctrl-C 退出")
    history: list[str] = []
    while True:
        try:
            q = input("\n问> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/reset":
            history.clear()
            print("(已清空对话)")
            continue
        standalone = once(q, history)
        history.append(standalone)
        if len(history) > 6:
            history = history[-6:]


if __name__ == "__main__":
    sys.exit(main())