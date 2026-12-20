"""进阶版 RAG 管线：改写 -> 多查询扩展 -> 混合召回 -> 重排 -> MMR -> 父块扩展 -> 上下文压缩。"""
import copy
import time
from collections import defaultdict

from .heading import exact_section_matches

from .cache import LRUCache, make_cache_key
from .compressor import build_contexts
from .config import (
    ABSTAIN_MIN_SCORE,
    CACHE_SIZE,
    RERANK_POOL,
    TOP_K_EACH,
    TOP_K_RETRIEVE,
    TOP_N_RERANK,
)
from .generator import stream_answer, stream_extractive
from .query import expand_queries, resolve_followup
from .reranker import mmr_select, rerank_all
from .retriever import Retriever, rrf_fuse
from .store import VectorIndex, ingest as _ingest


class RAGPipeline:
    def __init__(self, index_dir=None, cache_size: int = CACHE_SIZE):
        self.index = VectorIndex.load(index_dir)
        self.retriever = Retriever(self.index)
        self.cache = LRUCache(cache_size)
        # 小节标题/文档标题与用户问题完全字面匹配时，视为强相关信号，不参与低置信拒答
        terms = {x.section.strip().lower() for x in self.index.parents}
        terms |= {x.title.strip().lower() for x in self.index.parents}
        self._heading_terms = sorted((t for t in terms if len(t) >= 2), key=len, reverse=True)
        # 小节标题精确命中时的检索注入：课程笔记里「请概括「XX」这一节」必须能召回对应小节
        self._parent_first_child: dict[str, int] = {}
        for ci, ch in enumerate(self.index.children):
            self._parent_first_child.setdefault(ch.parent_id, ci)

    @staticmethod
    def ingest(raw_dir=None, index_dir=None, incremental: bool = True) -> dict:
        return _ingest(raw_dir=raw_dir, index_dir=index_dir, incremental=incremental)

    def summary(self) -> dict:
        return {
            "docs": len({c.doc_id for c in self.index.children}),
            "subjects": sorted({c.subject for c in self.index.children}),
            "parents": len(self.index.parents),
            "children": len(self.index.children),
            "dim": int(self.index.vectors.shape[1]) if self.index.vectors.size else 512,
        }

    def retrieve(
        self,
        question: str,
        history: list[str] | None = None,
        subject: str | None = None,
        mode: str = "hybrid",
        use_rewrite: bool = True,
        use_multi_query: bool = True,
        use_rerank: bool = True,
        use_parent: bool = True,
        use_compress: bool = True,
        use_mmr: bool = True,
        top_n: int = TOP_N_RERANK,
        top_k: int = TOP_K_RETRIEVE,
    ) -> tuple[list[dict], dict]:
        t_all = time.perf_counter()
        q = question.strip()
        allowed = self.retriever.allowed_indices(subject)

        t0 = time.perf_counter()
        standalone = resolve_followup(q, history) if use_rewrite else q
        rewrite_ms = (time.perf_counter() - t0) * 1000
        variants = expand_queries(standalone) if (use_multi_query and mode == "hybrid") else [("original", standalone)]

        # 精确小节标题命中：按标题从长到短匹配，避免短标题被长标题包含时重复注入
        matched_sections, matched_parents = exact_section_matches(standalone, self.index.parents)

        key = make_cache_key(
            {
                "standalone": standalone,
                "subject": subject or "all",
                "mode": mode,
                "use_multi_query": use_multi_query,
                "use_rerank": use_rerank,
                "use_parent": use_parent,
                "use_compress": use_compress,
                "use_mmr": use_mmr,
                "top_n": top_n,
                "top_k": top_k,
            }
        )
        cached = self.cache.get(key)
        if cached is not None:
            contexts, stats = copy.deepcopy(cached)
            stats["cache_hit"] = True
            stats["total_ms"] = round((time.perf_counter() - t_all) * 1000, 2)
            return contexts, stats

        stats = {
            "question": q,
            "standalone": standalone,
            "rewritten": standalone != q,
            "history_turns": len(history or []),
            "variants": [{"kind": k, "text": t} for k, t in variants],
            "mode": mode,
            "subject_filter": subject or "all",
            "use_rewrite": use_rewrite,
            "use_multi_query": use_multi_query,
            "use_rerank": use_rerank,
            "use_parent": use_parent,
            "use_compress": use_compress,
            "use_mmr": use_mmr,
            "rewrite_ms": round(rewrite_ms, 2),
            "retrieve_ms": 0.0,
            "rerank_ms": 0.0,
            "compress_ms": 0.0,
            "candidates": 0,
            "rerank_candidates": 0,
            "cache_hit": False,
            "heading_boost_sections": matched_sections,
        }

        if allowed is not None and len(allowed) == 0:
            stats.update(
                contexts=0, chars_before=0, chars_after=0, compression_ratio=0.0, saved_pct=0.0,
                top_score=0.0, abstain=bool(ABSTAIN_MIN_SCORE > 0),
            )
            stats["total_ms"] = round((time.perf_counter() - t_all) * 1000, 2)
            return [], stats

        t0 = time.perf_counter()
        score_map: dict[int, float] = {}
        if mode == "dense":
            res = self.retriever.dense_search(standalone, k=max(top_k, RERANK_POOL), allowed=allowed)
            candidates = [i for i, _ in res]
            score_map = dict(res)
        elif mode == "bm25":
            res = self.retriever.bm25_search(standalone, k=max(top_k, RERANK_POOL), allowed=allowed)
            candidates = [i for i, _ in res]
            score_map = dict(res)
        else:
            # hybrid
            if use_multi_query:
                pool_size = max(RERANK_POOL * 2, top_k)
                candidates, info = self.retriever.multi_query_candidates(
                    variants, allowed=allowed, k_each=TOP_K_EACH, pool_size=pool_size, original_query=standalone
                )
                stats["candidate_info"] = info
                fb = self.retriever.hybrid_search(standalone, k=max(top_k, RERANK_POOL), allowed=allowed)
                score_map = dict(fb)
            else:
                fb = self.retriever.hybrid_search(standalone, k=max(RERANK_POOL * 2, top_k), allowed=allowed)
                candidates = [i for i, _ in fb]
                score_map = dict(fb)
        retrieve_ms = (time.perf_counter() - t0) * 1000
        stats["candidates"] = len(candidates)

        t0 = time.perf_counter()
        if use_rerank and candidates:
            reranked = rerank_all(standalone, candidates, self.index.children)
            stats["rerank_candidates"] = len(candidates)
            ranked = reranked
        else:
            ranked = sorted(((i, score_map.get(i, 0.0)) for i in candidates), key=lambda x: (-x[1], x[0]))
        rerank_ms = (time.perf_counter() - t0) * 1000 if use_rerank else 0.0
        top_score = float(ranked[0][1]) if ranked else 0.0
        heading_hit = any(t in standalone.lower() for t in self._heading_terms)
        abstain = bool(
            use_rerank and ABSTAIN_MIN_SCORE > 0 and top_score < ABSTAIN_MIN_SCORE and not heading_hit
        )
        stats["heading_hit"] = heading_hit

        # 选择最终进入上下文的片段：MMR 在前 top_n*2 中做相关性/多样性折中
        if use_mmr and len(ranked) > 1:
            head = ranked[: max(top_n * 2, top_n)]
            chosen = mmr_select(head, self.index.vectors, top_n=top_n)
            score_lookup = dict(ranked)
            selected_scores = [(i, score_lookup.get(i, 0.0)) for i in chosen]
        else:
            selected_scores = ranked[:top_n]

        # 精确小节标题命中的父块强制进入上下文（依旧遵守 subject/allowed 过滤与 top_n 上限）
        allowed_set = set(allowed) if allowed is not None else None
        boosted_idx: list[int] = []
        for pid in matched_parents:
            ci = self._parent_first_child.get(pid)
            if ci is None:
                continue
            if allowed_set is not None and ci not in allowed_set:
                continue
            if ci not in boosted_idx:
                boosted_idx.append(ci)
        if boosted_idx:
            score_lookup = dict(ranked)
            already = {i for i, _ in selected_scores}
            boosted = [(ci, score_lookup.get(ci, 1.0)) for ci in boosted_idx if ci not in already]
            selected_scores = (boosted + selected_scores)[: max(top_n, len(boosted))]

        t0 = time.perf_counter()
        contexts, comp_stats = build_contexts(
            selected_scores, self.index, standalone, use_parent=use_parent, use_compress=use_compress
        )
        compress_ms = (time.perf_counter() - t0) * 1000

        stats.update(
            retrieve_ms=round(retrieve_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            compress_ms=round(compress_ms, 2),
        )
        stats.update(comp_stats)
        stats["top_score"] = round(top_score, 4)
        stats["abstain"] = abstain
        stats["total_ms"] = round((time.perf_counter() - t_all) * 1000, 2)
        self.cache.put(key, (copy.deepcopy(contexts), copy.deepcopy(stats)))
        return contexts, stats

    def answer(
        self,
        question: str,
        history: list[str] | None = None,
        **retrieve_kwargs,
    ):
        """流式事件生成器：citations -> token* -> done。"""
        t_all = time.perf_counter()
        contexts, stats = self.retrieve(question, history=history, **retrieve_kwargs)
        yield {
            "type": "citations",
            # 拒答时不展示低相关来源，避免 UI 用无关卡片误导用户
            "sources": [] if stats.get("abstain") else contexts,
            "stats": stats,
            "rewritten_query": stats["standalone"] if stats.get("rewritten") else "",
            "variants": stats.get("variants", []),
        }
        t0 = time.perf_counter()
        if stats.get("abstain"):
            # 检索最高相关性低于标定阈值：直接拒答，不把不可靠片段交给模型编答案
            yield {"type": "token", "text": "根据现有资料无法回答。"}
        else:
            try:
                for tok in stream_answer(question.strip(), contexts, stats.get("standalone")):
                    yield {"type": "token", "text": tok}
            except Exception as exc:  # 模型接口失败时回退离线摘要，保证服务可用
                yield {"type": "token", "text": f"\n\n【模型接口调用失败（{type(exc).__name__}），已切换离线摘要】\n"}
                for tok in stream_extractive(stats.get("standalone") or question.strip(), contexts):
                    yield {"type": "token", "text": tok}
        stats["generate_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        stats["total_ms"] = round((time.perf_counter() - t_all) * 1000, 2)
        yield {"type": "done", "stats": stats}