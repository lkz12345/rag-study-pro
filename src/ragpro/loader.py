"""文档加载与父子分块。

- 父块（ParentBlock）：一个 Markdown 二级标题下的完整小节，用于给大模型补全上下文；
- 子块（ChildChunk）：父块按句子边界切分出的短片段（<=180 字，40 字重叠），用于向量/BM25 检索与评测。
"""
import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CHILD_MAX_CHARS, CHILD_OVERLAP, RAW_DIR
from .textutil import split_sentences


@dataclass
class ParentBlock:
    parent_id: str
    doc_id: str
    subject: str
    title: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChildChunk:
    child_id: str
    parent_id: str
    doc_id: str
    subject: str
    title: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_child(text: str, max_chars: int = CHILD_MAX_CHARS, overlap: int = CHILD_OVERLAP) -> list[str]:
    sents = split_sentences(text)
    if not sents:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sents:
        if cur and cur_len + len(s) > max_chars:
            chunks.append("".join(cur))
            # 从当前缓冲末尾按句保留重叠，避免把跨句语义切断
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(cur):
                if carry_len + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev)
            cur = carry
            cur_len = carry_len
        cur.append(s)
        cur_len += len(s)
    if cur:
        chunks.append("".join(cur))
    return chunks


def parse_markdown(path: Path, rel: str) -> tuple[list[ParentBlock], list[ChildChunk]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    title = ""
    sections: list[tuple[str, list[str]]] = []
    cur_name, cur_buf = "", []
    for line in lines:
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            if cur_name or cur_buf:
                sections.append((cur_name, cur_buf))
            cur_name, cur_buf = line[3:].strip(), []
        else:
            cur_buf.append(line)
    if cur_name or cur_buf:
        sections.append((cur_name, cur_buf))

    subject = rel.split("/")[0]
    parents: list[ParentBlock] = []
    children: list[ChildChunk] = []
    for sec_name, buf in sections:
        body = "\n".join(buf).strip()
        if not body:
            continue
        sec = sec_name or title
        parent_id = f"{rel}#{sec}"
        parents.append(ParentBlock(parent_id, rel, subject, title, sec, body))
        for j, piece in enumerate(_split_child(body), 1):
            child_id = f"{parent_id}-c{j}"
            children.append(ChildChunk(child_id, parent_id, rel, subject, title, sec, piece))
    return parents, children


def load_documents(raw_dir: Path | None = None) -> tuple[list[ParentBlock], list[ChildChunk]]:
    raw_dir = raw_dir or RAW_DIR
    parents: list[ParentBlock] = []
    children: list[ChildChunk] = []
    for p in sorted(raw_dir.rglob("*.md")):
        ps, cs = parse_markdown(p, p.relative_to(raw_dir).as_posix())
        parents.extend(ps)
        children.extend(cs)
    return parents, children


def file_hashes(raw_dir: Path | None = None) -> dict[str, str]:
    """返回 {doc_id: sha256}，用于增量入库时识别新增、修改、删除的文档。"""
    raw_dir = raw_dir or RAW_DIR
    out: dict[str, str] = {}
    for p in sorted(raw_dir.rglob("*.md")):
        rel = p.relative_to(raw_dir).as_posix()
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out