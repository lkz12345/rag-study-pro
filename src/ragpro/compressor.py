"""父块上下文扩展与句子级上下文压缩。"""
from .config import COMPRESS_MAX_CHARS
from .textutil import overlap_score, split_sentences


def compress_text(query: str, text: str, max_chars: int = COMPRESS_MAX_CHARS) -> tuple[str, int, int]:
    """从一段文本中挑选与问题最相关的句子拼成不超过 max_chars 的片段，保持句子原始顺序。"""
    orig_len = len(text)
    if orig_len <= max_chars:
        return text, orig_len, orig_len
    sents = split_sentences(text)
    if not sents:
        return text[:max_chars], orig_len, min(orig_len, max_chars)
    scored = []
    for pos, s in enumerate(sents):
        sc = overlap_score(query, s)
        if pos == 0:
            sc += 0.12  # 小节首句通常是总述，保留一点位置先验
        scored.append((pos, sc, s))
    scored.sort(key=lambda x: (-x[1], x[0]))
    chosen: list[tuple[int, str]] = []
    used = 0
    for pos, _, s in scored:
        if used + len(s) > max_chars:
            continue
        chosen.append((pos, s))
        used += len(s)
    if not chosen:
        first = sents[0][:max_chars]
        return first, orig_len, len(first)
    chosen.sort(key=lambda x: x[0])
    out = "".join(s for _, s in chosen)
    return out, orig_len, len(out)


def build_contexts(
    scored: list[tuple[int, float]],
    index,
    query: str,
    use_parent: bool = True,
    use_compress: bool = True,
    max_compress_chars: int = COMPRESS_MAX_CHARS,
) -> tuple[list[dict], dict]:
    """把重排后的 (child_idx, score) 转成最终送入大模型的上下文，并返回压缩统计。"""
    contexts: list[dict] = []
    seen_keys: set[str] = set()
    before_chars = 0
    after_chars = 0
    dedup_dropped = 0
    for rank, (ci, score) in enumerate(scored, 1):
        child = index.children[ci]
        if use_parent:
            parent = index.parent_map.get(child.parent_id)
            raw_text = parent.text if parent else child.text
            key = child.parent_id
        else:
            raw_text = child.text
            key = child.child_id
        if key in seen_keys:
            dedup_dropped += 1
            continue
        seen_keys.add(key)
        before_chars += len(raw_text)
        if use_compress:
            text, _, after = compress_text(query, raw_text, max_compress_chars)
        else:
            text, after = raw_text, len(raw_text)
        after_chars += after
        contexts.append(
            {
                "child_id": child.child_id,
                "parent_id": child.parent_id,
                "doc_id": child.doc_id,
                "subject": child.subject,
                "title": child.title,
                "section": child.section,
                "text": text,
                "score": round(float(score), 4),
                "rank": rank,
            }
        )
    ratio = (after_chars / before_chars) if before_chars else 0.0
    stats = {
        "selected": len(scored),
        "contexts": len(contexts),
        "dedup_dropped": dedup_dropped,
        "parent_expansion": bool(use_parent),
        "compression": bool(use_compress),
        "chars_before": before_chars,
        "chars_after": after_chars,
        "compression_ratio": round(ratio, 4),
        "saved_pct": round((1 - ratio) * 100, 1) if before_chars else 0.0,
    }
    return contexts, stats