"""小节标题精确命中与父块优先注入（供在线检索与离线评测共用）。"""
from __future__ import annotations

from collections import defaultdict


def exact_section_matches(
    question: str,
    parents,
    allowed_subjects: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """返回 (命中的规范小节标题列表, 对应 parent_id 列表)。

    匹配采用标题字面子串；按标题从长到短匹配，若短标题已被更长命中标题包含则跳过，
    避免「请概括『HashMap 并发问题与 ConcurrentHashMap』」同时注入『并发问题』小节。
    """
    q_lower = question.strip().lower()
    by_section: dict[str, list[str]] = defaultdict(list)
    for x in parents:
        if allowed_subjects is not None and x.subject not in allowed_subjects:
            continue
        by_section[x.section.strip().lower()].append(x.parent_id)

    matched_sections: list[str] = []
    matched_parents: list[str] = []
    for sec, pids in sorted(by_section.items(), key=lambda kv: -len(kv[0])):
        if len(sec) < 2 or sec not in q_lower:
            continue
        if any(sec in longer for longer in matched_sections):
            continue
        matched_sections.append(sec)
        for pid in pids:
            if pid not in matched_parents:
                matched_parents.append(pid)
    return matched_sections, matched_parents


def first_child_by_parent(children) -> dict[str, int]:
    first: dict[str, int] = {}
    for ci, ch in enumerate(children):
        first.setdefault(ch.parent_id, ci)
    return first


def boost_parents_to_front(
    scored: list[tuple[int, float]],
    children,
    parent_ids: list[str],
    keep: int | None = None,
    boost_score: float = 1.0,
) -> list[tuple[int, float]]:
    """把精确命中父块的首个子块强制放到候选最前；去重后可选截断 keep。"""
    if not parent_ids:
        return list(scored[:keep]) if keep is not None else list(scored)
    first = first_child_by_parent(children)
    lookup = dict(scored)
    boosted: list[tuple[int, float]] = []
    used: set[int] = set()
    for pid in parent_ids:
        ci = first.get(pid)
        if ci is None or ci in used:
            continue
        used.add(ci)
        boosted.append((ci, lookup.get(ci, boost_score)))
    rest = [(i, s) for i, s in scored if i not in used]
    out = boosted + rest
    return out[:keep] if keep is not None else out
