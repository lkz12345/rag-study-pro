"""Embedding、向量索引与增量入库。

索引文件（.index/）：
- vectors.npy  归一化后的子块向量矩阵
- children.json 子块列表
- parents.json  父块列表
- manifest.json 每个文档的 sha256 与构建信息（用于增量更新）
"""
import json
import time
from pathlib import Path

import numpy as np

from .config import EMBED_MODEL, INDEX_DIR, RAW_DIR
from .loader import ChildChunk, ParentBlock, file_hashes, load_documents, parse_markdown

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding

        _embedder = TextEmbedding(model_name=EMBED_MODEL)
    return _embedder


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.zeros((0, 512), dtype=np.float32)
    vecs = list(get_embedder().passage_embed(texts, batch_size=batch_size))
    m = np.asarray(vecs, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def embed_query(query: str) -> np.ndarray:
    v = next(iter(get_embedder().query_embed([query])))
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def child_index_text(c: ChildChunk) -> str:
    """写入向量的文本：带上标题与小节名，补足简短子块的主题信息。"""
    return f"{c.title} {c.section}\n{c.text}"


class VectorIndex:
    def __init__(self, children: list[ChildChunk], parents: list[ParentBlock], vectors: np.ndarray):
        self.children = children
        self.parents = parents
        self.parent_map = {p.parent_id: p for p in parents}
        self.vectors = vectors

    def search(self, qvec: np.ndarray, k: int = 10, allowed: list[int] | None = None) -> list[tuple[int, float]]:
        if not self.children or k <= 0:
            return []
        scores = self.vectors @ qvec
        if allowed is not None:
            mask = np.full(len(self.children), False)
            if allowed:
                mask[np.asarray(allowed, dtype=np.int64)] = True
            scores = np.where(mask, scores, -np.inf)
        k = min(k, len(self.children))
        idx = np.argsort(-scores)[:k]
        out = []
        for i in idx:
            s = float(scores[i])
            if np.isneginf(s):
                continue
            out.append((int(i), s))
        return out

    def save(self, index_dir: Path | None = None) -> None:
        d = index_dir or INDEX_DIR
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "children.json").write_text(
            json.dumps([c.to_dict() for c in self.children], ensure_ascii=False), encoding="utf-8"
        )
        (d / "parents.json").write_text(
            json.dumps([p.to_dict() for p in self.parents], ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: Path | None = None) -> "VectorIndex":
        d = index_dir or INDEX_DIR
        children = [ChildChunk(**x) for x in json.loads((d / "children.json").read_text(encoding="utf-8"))]
        parents = [ParentBlock(**x) for x in json.loads((d / "parents.json").read_text(encoding="utf-8"))]
        vectors = np.load(d / "vectors.npy")
        return cls(children, parents, vectors)

    @classmethod
    def build(cls, children: list[ChildChunk], parents: list[ParentBlock]) -> "VectorIndex":
        return cls(children, parents, embed_passages([child_index_text(c) for c in children]))


def _write_manifest(index_dir: Path, hashes: dict[str, str], parents: list[ParentBlock], children: list[ChildChunk]) -> None:
    manifest = {
        "files": hashes,
        "docs": len(hashes),
        "parents": len(parents),
        "children": len(children),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def ingest(raw_dir: Path | None = None, index_dir: Path | None = None, incremental: bool = True) -> dict:
    """建立或更新索引；incremental=True 时只重新计算新增/修改的文档，并删除已删除文档的片段。"""
    raw_dir = raw_dir or RAW_DIR
    index_dir = index_dir or INDEX_DIR
    t0 = time.perf_counter()
    hashes = file_hashes(raw_dir)
    manifest_path = index_dir / "manifest.json"
    stats = {
        "mode": "full",
        "docs": len(hashes),
        "added": len(hashes),
        "updated": 0,
        "removed": 0,
        "unchanged": 0,
        "parents": 0,
        "children": 0,
        "dim": 512,
        "elapsed_ms": 0.0,
    }

    can_incremental = (
        incremental
        and manifest_path.exists()
        and (index_dir / "vectors.npy").exists()
        and (index_dir / "children.json").exists()
        and (index_dir / "parents.json").exists()
    )
    if can_incremental:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        old_hashes: dict[str, str] = manifest.get("files", {})
        added = sorted(d for d in hashes if d not in old_hashes)
        updated = sorted(d for d in hashes if d in old_hashes and old_hashes[d] != hashes[d])
        removed = sorted(d for d in old_hashes if d not in hashes)
        changed = added + updated
        stats.update(
            mode="incremental",
            added=len(added),
            updated=len(updated),
            removed=len(removed),
            unchanged=len(hashes) - len(changed),
        )
        if not changed and not removed:
            idx = VectorIndex.load(index_dir)
            stats.update(parents=len(idx.parents), children=len(idx.children), dim=int(idx.vectors.shape[1]) if idx.vectors.size else 512)
            stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return stats

        idx = VectorIndex.load(index_dir)
        drop_docs = set(changed) | set(removed)
        keep_pos = [i for i, c in enumerate(idx.children) if c.doc_id not in drop_docs]
        keep_children = [idx.children[i] for i in keep_pos]
        keep_vectors = idx.vectors[keep_pos] if len(keep_pos) else np.zeros((0, 512), dtype=np.float32)
        keep_parents = [p for p in idx.parents if p.doc_id not in drop_docs]

        new_parents: list[ParentBlock] = []
        new_children: list[ChildChunk] = []
        for doc in sorted(changed):
            ps, cs = parse_markdown(raw_dir / doc, doc)
            new_parents.extend(ps)
            new_children.extend(cs)
        new_vecs = embed_passages([child_index_text(c) for c in new_children])
        vectors = np.vstack([keep_vectors, new_vecs]) if len(keep_vectors) else new_vecs
        children = keep_children + new_children
        parents = sorted(keep_parents + new_parents, key=lambda p: p.parent_id)
        VectorIndex(children, parents, vectors).save(index_dir)
        _write_manifest(index_dir, hashes, parents, children)
        stats.update(parents=len(parents), children=len(children), dim=int(vectors.shape[1]) if vectors.size else 512)
        stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return stats

    parents, children = load_documents(raw_dir)
    idx = VectorIndex.build(children, parents)
    idx.save(index_dir)
    _write_manifest(index_dir, hashes, parents, children)
    stats.update(mode="full", parents=len(parents), children=len(children), dim=int(idx.vectors.shape[1]) if idx.vectors.size else 512)
    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return stats


def index_summary(index_dir: Path | None = None) -> dict:
    idx = VectorIndex.load(index_dir)
    return {
        "docs": len({c.doc_id for c in idx.children}),
        "subjects": sorted({c.subject for c in idx.children}),
        "parents": len(idx.parents),
        "children": len(idx.children),
        "dim": int(idx.vectors.shape[1]) if idx.vectors.size else 512,
    }