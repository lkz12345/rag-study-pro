"""BM25、向量检索、混合检索与多查询 RRF 融合。"""
from collections import Counter

import numpy as np

from .config import RERANK_POOL, RRF_K, TOP_K_EACH
from .store import VectorIndex, child_index_text, embed_query
from .textutil import tokenize


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(t) for t in texts]
        self.n = len(self.docs)
        self.doc_len = np.asarray([len(d) for d in self.docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.df: Counter = Counter()
        for d in self.docs:
            self.df.update(set(d))
        self.idf = {w: float(np.log(1 + (self.n - f + 0.5) / (f + 0.5))) for w, f in self.df.items()}

    def scores(self, query: str, allowed: list[int] | None = None) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        if not self.n or self.avgdl == 0:
            return out
        q = [w for w in tokenize(query) if w in self.idf]
        if not q:
            return out
        idxs = allowed if allowed is not None else range(self.n)
        for i in idxs:
            tf = Counter(self.docs[i])
            dl = self.doc_len[i]
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out

    def search(self, query: str, k: int = 10, allowed: list[int] | None = None) -> list[tuple[int, float]]:
        sc = self.scores(query, allowed)
        if allowed is not None:
            if not allowed:
                return []
            allow_set = set(allowed)
            order = [i for i in np.argsort(-sc) if int(i) in allow_set and sc[i] > 0][:k]
        else:
            order = [int(i) for i in np.argsort(-sc) if sc[i] > 0][:k]
        return [(int(i), float(sc[i])) for i in order]


def rrf_fuse(ranked_lists: list[list], k: int = RRF_K, top_m: int | None = None) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：Σ 1/(k + rank)，rank 从 1 开始。列表元素可为 (idx, score) 或 idx。"""
    scores: dict[int, float] = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst, 1):
            idx = item[0] if isinstance(item, (tuple, list)) else item
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return fused[:top_m] if top_m is not None else fused


class Retriever:
    def __init__(self, index: VectorIndex, k_each: int = TOP_K_EACH, rrf_k: int = RRF_K):
        self.index = index
        self.k_each = k_each
        self.rrf_k = rrf_k
        self.bm25 = BM25([child_index_text(c) for c in index.children])
        self.subject_indices: dict[str, list[int]] = {}
        for i, c in enumerate(index.children):
            self.subject_indices.setdefault(c.subject, []).append(i)

    def allowed_indices(self, subject: str | None) -> list[int] | None:
        if not subject or subject == "all":
            return None
        return self.subject_indices.get(subject, [])

    def dense_search(self, query: str, k: int = 10, allowed: list[int] | None = None) -> list[tuple[int, float]]:
        return self.index.search(embed_query(query), k=k, allowed=allowed)

    def bm25_search(self, query: str, k: int = 10, allowed: list[int] | None = None) -> list[tuple[int, float]]:
        return self.bm25.search(query, k=k, allowed=allowed)

    def base_candidates(self, query: str, k_each: int | None = None, allowed: list[int] | None = None) -> list[int]:
        k = k_each or self.k_each
        d = self.dense_search(query, k=k, allowed=allowed)
        b = self.bm25_search(query, k=k, allowed=allowed)
        return [i for i, _ in rrf_fuse([d, b], k=self.rrf_k)]

    def hybrid_search(
        self, query: str, k: int = 10, k_each: int | None = None, allowed: list[int] | None = None
    ) -> list[tuple[int, float]]:
        k = k_each or self.k_each
        d = self.dense_search(query, k=k, allowed=allowed)
        b = self.bm25_search(query, k=k, allowed=allowed)
        return rrf_fuse([d, b], k=self.rrf_k, top_m=k)

    def multi_query_candidates(
        self,
        variants: list[tuple[str, str]],
        allowed: list[int] | None = None,
        k_each: int | None = None,
        pool_size: int = RERANK_POOL * 2,
        original_query: str | None = None,
    ) -> tuple[list[int], dict]:
        """每个查询变体各跑 dense + BM25，把所有排名列表做 RRF 融合。

        同时保证 original_query 的基础候选（dense+BM25 各 k_each）一定进入候选池，
        这样离线评测时同一份重排分数可以同时给出 hybrid+rerank 与 advanced 两个排名。
        """
        k = k_each or self.k_each
        lists: list[list[tuple[int, float]]] = []
        per_variant = []
        for kind, q in variants:
            d = self.dense_search(q, k=k, allowed=allowed)
            b = self.bm25_search(q, k=k, allowed=allowed)
            lists.extend([d, b])
            per_variant.append({"kind": kind, "query": q, "dense": len(d), "bm25": len(b)})
        fused = rrf_fuse(lists, k=self.rrf_k, top_m=pool_size)
        pool = [i for i, _ in fused]
        base = []
        if original_query is not None:
            base = self.base_candidates(original_query, k_each=k, allowed=allowed)
            for i in base:
                if i not in pool:
                    pool.append(i)
        info = {
            "per_variant": per_variant,
            "rrf_candidates": len(fused),
            "base_candidates": len(base),
            "pool_size": len(pool),
        }
        return pool, info