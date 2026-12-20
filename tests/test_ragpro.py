"""进阶版 RAG 自动化测试：覆盖分块、检索、改写、MMR、压缩、缓存、增量索引、API。"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from ragpro.cache import LRUCache, make_cache_key  # noqa: E402
from ragpro.compressor import build_contexts, compress_text  # noqa: E402
from ragpro.config import CHILD_MAX_CHARS  # noqa: E402
from ragpro.loader import ChildChunk, ParentBlock, load_documents  # noqa: E402
from ragpro.query import expand_queries, lexicon_expand, resolve_followup  # noqa: E402
from ragpro.reranker import mmr_select  # noqa: E402
from ragpro.retriever import BM25, Retriever, rrf_fuse  # noqa: E402
from ragpro.store import VectorIndex, ingest  # noqa: E402
from ragpro.textutil import extract_keywords, split_sentences, tokenize  # noqa: E402

HAS_INDEX = (ROOT / ".index" / "vectors.npy").exists()


def _norm(rows):
    m = np.asarray(rows, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _mini_index():
    children = [
        ChildChunk("p1-c1", "p1", "db/a.md", "db", "数据库索引", "B+ 树", "B+ 树非叶子节点只存键值和指针。"),
        ChildChunk("p1-c2", "p1", "db/a.md", "db", "数据库索引", "B+ 树", "叶子节点用双向链表连接。"),
        ChildChunk("p2-c1", "p2", "net/tcp.md", "net", "TCP", "滑动窗口", "TCP 用滑动窗口做流量控制，窗口字段由接收方通告。"),
        ChildChunk("p3-c1", "p3", "db/b.md", "db", "事务", "隔离级别", "读已提交每条语句生成新的 ReadView，可重复读只生成一次。"),
    ]
    parents = [
        ParentBlock("p1", "db/a.md", "db", "数据库索引", "B+ 树", "B+ 树非叶子节点只存键值和指针。叶子节点用双向链表连接，方便范围查询。"),
        ParentBlock("p2", "net/tcp.md", "net", "TCP", "滑动窗口", "TCP 用滑动窗口做流量控制，窗口字段由接收方通告，发送窗口取拥塞窗口和接收窗口较小值。"),
        ParentBlock("p3", "db/b.md", "db", "事务", "隔离级别", "读已提交每条语句生成新的 ReadView，可重复读只生成一次，因此同一事务内多次读结果一致。"),
    ]
    vectors = _norm([[1.0, 0.0], [0.98, 0.2], [0.0, 1.0], [0.5, 0.5]])
    return VectorIndex(children, parents, vectors)


def test_loader_parent_child_invariants():
    parents, children = load_documents()
    p_ids = {p.parent_id for p in parents}
    assert len({p.doc_id for p in parents}) == 48
    assert len(parents) >= 140 and len(children) > len(parents)
    assert all(c.parent_id in p_ids for c in children)
    assert all(c.text.strip() for c in children)
    assert all(c.child_id.startswith(c.parent_id + "-c") for c in children)
    # 分句器：句子滑窗后绝大多数子块不超过 180 字，且每个父块至少有一个子块
    avg = sum(len(c.text) for c in children) / len(children)
    assert 90 < avg < CHILD_MAX_CHARS
    assert sum(len(c.text) > 280 for c in children) == 0
    covered = {c.parent_id for c in children}
    assert covered == p_ids


def test_tokenize_and_keywords():
    assert "三次" in tokenize("TCP 三次握手") and "握手" in tokenize("TCP 三次握手")
    assert "tcp" in tokenize("TCP 是可靠传输协议")
    kw = extract_keywords("为什么 TCP 要三次握手而不是两次？")
    assert "tcp" in kw and "三次握手" in kw
    assert "为什么" not in kw and "而不是" not in kw
    assert split_sentences("第一句。第二句！第三句？") == ["第一句。", "第二句！", "第三句？"]


def test_bm25_ranking_and_filter():
    bm = BM25(["TCP 三次握手 可靠传输 滑动窗口", "红烧肉 做法 调料", "数据库 索引 B+树"])
    res = bm.search("为什么 TCP 要三次握手", k=3)
    assert res and res[0][0] == 0
    only = bm.search("TCP 三次握手 红烧肉", k=3, allowed=[1, 2])
    assert all(i in (1, 2) for i, _ in only)


def test_rrf_fuse():
    a = [(1, 0.9), (2, 0.8)]
    b = [(2, 5.0), (3, 4.0)]
    fused = rrf_fuse([a, b], k=60)
    assert fused[0][0] == 2  # 同时出现在两路
    assert math.isclose(fused[0][1], 1 / 62 + 1 / 61, rel_tol=1e-9)
    assert fused[1][0] == 1


def test_followup_rewrite_and_queries():
    assert resolve_followup("它多久生成一次？", []) == "它多久生成一次？"
    assert resolve_followup("TCP 为什么是三次握手？", ["MVCC 的 ReadView 是什么？"]) == "TCP 为什么是三次握手？"
    rewritten = resolve_followup("那它多久生成一次？", ["MVCC 里的 ReadView 包含什么？"])
    assert rewritten == "MVCC 里的 ReadView 包含什么？ 那它多久生成一次？"
    assert resolve_followup("那如果是超时重传呢？", ["快恢复怎么调整窗口？"]).startswith("快恢复")
    # 重复提交同一追问不应重复拼接（服务端历史保存的是改写后的完整问题）
    once = "MVCC 里的 ReadView 包含什么？ 那它多久生成一次？"
    assert resolve_followup("那它多久生成一次？", [once]) == once
    vs = expand_queries("TCP 为什么三次握手，而不是两次？")
    kinds = [k for k, _ in vs]
    assert kinds[0] == "original" and "keywords" in kinds and "lexicon" in kinds
    assert "三次握手" in lexicon_expand("TCP 为什么三次握手")
    assert lexicon_expand("今天天气怎么样") == ""


def test_vector_search_allowed_and_retriever_metadata():
    idx = _mini_index()
    q = _norm([[0.0, 1.0]])[0]
    res = idx.search(q, k=4)
    assert res[0][0] == 2
    res_allowed = idx.search(q, k=4, allowed=[0, 1, 3])
    assert all(i != 2 for i, _ in res_allowed) and res_allowed[0][0] == 3
    ret = Retriever(idx)
    assert ret.allowed_indices(None) is None
    assert ret.allowed_indices("db") == [0, 1, 3]
    assert ret.allowed_indices("__unknown__") == []
    only_db = ret.bm25_search("TCP 滑动窗口 流量控制", k=3, allowed=[0, 1, 3])
    assert all(i in (0, 1, 3) for i, _ in only_db)


def test_mmr_prefers_diverse_result():
    vectors = _norm([[1.0, 0.0], [0.99, 0.05], [0.0, 1.0]])
    ranked = [(0, 0.90), (1, 0.89), (2, 0.50)]
    picked = mmr_select(ranked, vectors, top_n=2, lambda_rel=0.7)
    assert picked[0] == 0 and picked[1] == 2


def test_compress_text_reduces_chars_and_keeps_order():
    text = (
        "这是开头总述，介绍字符串匹配。"
        "KMP 算法先求 next 数组，匹配失败时模式串回退，时间复杂度 O(n+m)。"
        "这一段讲无关的图算法，Dijkstra 不能处理负权边，Floyd 复杂度 O(n³)。"
        "最后一句总结缓存映射与事务隔离级别。"
    )
    out, before, after = compress_text("KMP 的 next 数组怎么求", text, max_chars=52)
    assert before == len(text) and after == len(out) and after < before
    assert after <= 52 and "next" in out
    same, b2, a2 = compress_text("任意", "短文本。", max_chars=50)
    assert same == "短文本。" and b2 == a2 == len(same)


def test_build_contexts_parent_dedup_and_stats():
    idx = _mini_index()
    contexts, stats = build_contexts([(0, 0.9), (1, 0.8), (2, 0.7)], idx, "B+ 树 叶子节点", use_parent=True, use_compress=True, max_compress_chars=30)
    assert stats["selected"] == 3 and stats["dedup_dropped"] == 1 and len(contexts) == 2
    assert contexts[0]["parent_id"] == "p1" and contexts[0]["section"] == "B+ 树"
    assert all(len(c["text"]) <= 30 for c in contexts)
    assert 0 < stats["compression_ratio"] < 1
    # 关闭父块扩展时，两条同父块的子块不会被去重
    cs2, st2 = build_contexts([(0, 0.9), (1, 0.8)], idx, "B+ 树", use_parent=False, use_compress=False)
    assert len(cs2) == 2 and st2["compression_ratio"] == 1.0


def test_lru_cache_eviction():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)  # 淘汰最久未使用的 b
    assert c.get("b") is None and c.get("c") == 3 and c.get("a") == 1
    st = c.stats()
    assert st["hits"] == 3 and st["misses"] == 1 and st["evictions"] == 1 and st["size"] == 2
    assert make_cache_key({"a": 1, "b": 2}) == make_cache_key({"b": 2, "a": 1})


def test_incremental_ingest_add_update_remove(tmp_path, monkeypatch):
    from ragpro import store

    def fake_embed(texts, batch_size=32):
        if not texts:
            return np.zeros((0, 8), dtype=np.float32)
        return _norm([[float(len(t) % 5 + 1), 1.0, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6] for t in texts])

    monkeypatch.setattr(store, "embed_passages", fake_embed)
    raw, idx = tmp_path / "raw", tmp_path / "idx"
    (raw / "db").mkdir(parents=True)
    (raw / "db" / "a.md").write_text("# A\n## 小节一\nTCP 三次握手。可靠传输。\n## 小节二\n滑动窗口控制流量。\n", encoding="utf-8")
    (raw / "db" / "b.md").write_text("# B\n## 索引\nB+ 树叶子节点存数据。\n", encoding="utf-8")

    s1 = ingest(raw, idx, incremental=True)
    assert s1["mode"] == "full" and s1["docs"] == 2 and s1["added"] == 2 and s1["parents"] == 3 and s1["dim"] == 8
    i1 = VectorIndex.load(idx)
    assert i1.vectors.shape == (len(i1.children), 8)

    s2 = ingest(raw, idx, incremental=True)
    assert s2["mode"] == "incremental" and s2["added"] == 0 and s2["updated"] == 0 and s2["removed"] == 0 and s2["unchanged"] == 2

    (raw / "db" / "a.md").write_text("# A\n## 小节一\nTCP 三次握手。新增了一句内容。\n", encoding="utf-8")
    (raw / "db" / "b.md").unlink()
    (raw / "db" / "c.md").write_text("# C\n## 事务\nMVCC 用 ReadView 判断可见性。\n", encoding="utf-8")
    s3 = ingest(raw, idx, incremental=True)
    assert s3["mode"] == "incremental" and s3["added"] == 1 and s3["updated"] == 1 and s3["removed"] == 1 and s3["unchanged"] == 0
    i3 = VectorIndex.load(idx)
    assert {c.doc_id for c in i3.children} == {"db/a.md", "db/c.md"}
    assert i3.vectors.shape[0] == len(i3.children)
    assert not any("小节二" in c.section for c in i3.children)
    assert any("新增了一句内容" in c.text for c in i3.children)
    # 向量已归一化
    assert np.allclose(np.linalg.norm(i3.vectors, axis=1), 1.0, atol=1e-5)


@pytest.mark.skipif(not HAS_INDEX, reason="先运行 python -m ragpro.cli ingest 建立索引")
def test_pipeline_retrieve_followup_and_cache():
    from ragpro.pipeline import RAGPipeline

    p = RAGPipeline(cache_size=4)
    kw = dict(use_rerank=False, use_multi_query=False, use_mmr=False)
    ctx, st = p.retrieve("MVCC 里的 ReadView 包含什么，可见性怎么判断？", **kw)
    assert ctx and ctx[0]["doc_id"] == "db/mvcc-lock.md"
    assert st["cache_hit"] is False
    ctx2, st2 = p.retrieve("MVCC 里的 ReadView 包含什么，可见性怎么判断？", **kw)
    assert st2["cache_hit"] is True and [c["doc_id"] for c in ctx2] == [c["doc_id"] for c in ctx]
    assert st["compression_ratio"] <= 1.0
    # 多轮改写：带上上一轮问题后能定位到超时重传所在文档
    ctx3, st3 = p.retrieve(
        "那如果是超时重传，窗口和阈值又怎么变？",
        history=["TCP 收到三个重复的 ACK 之后会发生什么？快恢复怎么调整窗口？"],
        **kw,
    )
    assert st3["rewritten"] is True and "快恢复" in st3["standalone"]
    assert any(c["doc_id"] == "net/tcp-reliability.md" for c in ctx3)


@pytest.mark.skipif(not HAS_INDEX, reason="先运行 python -m ragpro.cli ingest 建立索引")
def test_server_sse_chat_followup_and_feedback(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import server
    from ragpro import config, pipeline as pl

    # SSE 接口测试不依赖真实 LLM Key，固定走离线抽取式，避免误调用付费接口
    monkeypatch.setattr(
        pl, "stream_answer",
        lambda question, contexts, standalone=None: pl.stream_extractive(standalone or question, contexts),
    )

    monkeypatch_path = tmp_path / "feedback.jsonl"
    old_path = config.FEEDBACK_PATH
    config.FEEDBACK_PATH = monkeypatch_path
    server.SESSIONS.clear()
    try:
        server.pipe = None
        client = TestClient(server.app)
        h = client.get("/api/health")
        assert h.status_code == 200 and h.json()["docs"] == 48 and h.json()["status"] == "ok"

        body = {
            "question": "TCP 收到三个重复的 ACK 之后会发生什么？",
            "session_id": "pytest-session",
            "mode": "bm25",
            "use_rerank": False,
            "use_multi_query": False,
            "use_mmr": False,
        }
        r = client.post("/api/chat", json=body)
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
        types = [e["type"] for e in events]
        assert types[0] == "start" and "citations" in types and "token" in types and types[-1] == "done"
        cit = next(e for e in events if e["type"] == "citations")
        assert cit["sources"] and cit["sources"][0]["doc_id"] == "net/tcp-reliability.md"
        done = events[-1]
        assert done["request_id"] == events[0]["request_id"]
        assert "离线演示模式" in "".join(e.get("text", "") for e in events if e["type"] == "token")

        r2 = client.post("/api/chat", json={
            "question": "那超时重传的时候呢？",
            "session_id": "pytest-session",
            "mode": "bm25",
            "use_rerank": False, "use_multi_query": False, "use_mmr": False,
        })
        ev2 = [json.loads(line[6:]) for line in r2.text.splitlines() if line.startswith("data: ")]
        cit2 = next(e for e in ev2 if e["type"] == "citations")
        assert cit2["stats"]["rewritten"] is True
        assert "TCP 收到三个重复的 ACK" in cit2["stats"]["standalone"]

        fb = client.post("/api/feedback", json={"request_id": done["request_id"], "rating": 1})
        assert fb.status_code == 200 and fb.json()["ok"] is True
        assert monkeypatch_path.exists() and json.loads(monkeypatch_path.read_text(encoding="utf-8").splitlines()[0])["rating"] == 1
        assert client.get("/api/stats").status_code == 200
        assert client.post("/api/reset", json={"session_id": "pytest-session"}).json()["ok"] is True
        assert "pytest-session" not in server.SESSIONS
    finally:
        config.FEEDBACK_PATH = old_path
        server.SESSIONS.clear()

def test_stream_llm_parses_openai_compatible_sse(monkeypatch):
    from ragpro import generator

    seen = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            return iter([
                'data: {"choices":[{"delta":{"content":"你好"}}]}',
                'data: {"choices":[{"delta":{"content":"，RAG"}}]}',
                "data: [DONE]",
            ])

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, json=json)
        return FakeResp()

    monkeypatch.setattr(generator, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(generator.httpx, "stream", fake_stream)
    out = "".join(generator.stream_llm([{"role": "user", "content": "hi"}]))
    assert out == "你好，RAG"
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert seen["json"]["stream"] is True


def test_low_confidence_abstain_skips_generation(tmp_path, monkeypatch):
    from ragpro import pipeline as pl

    idx = _mini_index()
    idx.save(tmp_path / "idx")
    monkeypatch.setattr(pl, "ABSTAIN_MIN_SCORE", 0.8)
    monkeypatch.setattr(pl, "rerank_all", lambda q, cands, children: [(cands[0], 0.1)])
    p = pl.RAGPipeline(index_dir=tmp_path / "idx")
    kw = dict(mode="bm25", use_rewrite=False, use_multi_query=False, use_rerank=True, use_mmr=False, top_n=1)
    _, st = p.retrieve("流量控制字段由谁通告？", **kw)
    assert st["abstain"] is True and st["top_score"] == 0.1

    def boom(*a, **k):
        raise AssertionError("低置信拒答不应调用生成模型")

    monkeypatch.setattr(pl, "stream_answer", boom)
    events = list(p.answer("流量控制字段由谁通告？", **kw))
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert "根据现有资料无法回答" in text

    monkeypatch.setattr(pl, "ABSTAIN_MIN_SCORE", 0.0)
    p2 = pl.RAGPipeline(index_dir=tmp_path / "idx")
    _, st2 = p2.retrieve("流量控制字段由谁通告？", **kw)
    assert st2["abstain"] is False


def test_exact_section_heading_injection(tmp_path, monkeypatch):
    """标题字面命中时，即使 reranker 把该小节打低分，也要强制放进上下文。"""
    from ragpro import pipeline as pl

    idx = _mini_index()
    idx.save(tmp_path / "idx")
    monkeypatch.setattr(pl, "ABSTAIN_MIN_SCORE", 0.0)

    def fake_rerank(q, cands, children):
        out = [(i, 0.9 if children[i].parent_id == "p2" else 0.1) for i in cands]
        return sorted(out, key=lambda x: (-x[1], x[0]))

    monkeypatch.setattr(pl, "rerank_all", fake_rerank)
    p = pl.RAGPipeline(index_dir=tmp_path / "idx")
    kw = dict(mode="bm25", use_rewrite=False, use_multi_query=False, use_rerank=True, use_mmr=False, top_n=1)
    ctx, st = p.retrieve("请概括「B+ 树」这一节的核心要点。", **kw)
    assert "b+ 树" in [s.lower() for s in st["heading_boost_sections"]]
    assert ctx and ctx[0]["section"] == "B+ 树"
    # subject 过滤仍生效：过滤到 net 时不能混入 db 的小节
    ctx_net, st_net = p.retrieve("请概括「B+ 树」这一节的核心要点。", subject="net", **kw)
    assert all(c["subject"] == "net" for c in ctx_net)
