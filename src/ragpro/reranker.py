"""Cross-encoder 重排（bge-reranker-base）与 MMR 多样性选择。"""
import math

import numpy as np

from .config import MMR_LAMBDA, RERANK_MODEL
from .store import child_index_text

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _reranker = TextCrossEncoder(model_name=RERANK_MODEL)
    return _reranker


def rerank_all(
    query: str,
    candidate_indices: list[int],
    children: list,
    return_scores: bool = True,
) -> list[tuple[int, float]]:
    """对候选池中所有子块逐一做 cross-encoder 打分，返回按重排分降序的 [(child_idx, sigmoid(score))]。"""
    if not candidate_indices:
        return []
    docs = [child_index_text(children[i]) for i in candidate_indices]
    raw_scores = list(get_reranker().rerank(query, docs))
    out = []
    for i, s in zip(candidate_indices, raw_scores):
        s = float(s)
        score = 1.0 / (1.0 + math.exp(-s)) if return_scores else s
        out.append((int(i), score))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def mmr_select(
    ranked: list[tuple[int, float]],
    vectors: np.ndarray,
    top_n: int = 4,
    lambda_rel: float = MMR_LAMBDA,
) -> list[int]:
    """Maximal Marginal Relevance：在相关性与多样性之间折中，避免选进内容几乎重复的片段。"""
    pool = [i for i, _ in ranked]
    if not pool or top_n <= 0:
        return []
    top_n = min(top_n, len(pool))
    rel = dict(ranked)  # sigmoid 后的重排分，天然在 0~1，可直接与余弦相似度折中
    selected: list[int] = []
    remaining = pool[:]
    while remaining and len(selected) < top_n:
        best_i, best_val = remaining[0], -1e18
        for i in remaining:
            if selected and len(vectors) > i:
                sim = max(float(np.dot(vectors[i], vectors[j])) for j in selected)
            else:
                sim = 0.0
            val = lambda_rel * rel[i] - (1 - lambda_rel) * sim
            if val > best_val:
                best_i, best_val = i, val
        selected.append(best_i)
        remaining.remove(best_i)
    return selected