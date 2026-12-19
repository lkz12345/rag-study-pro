"""文本工具：分句、分词、关键词抽取、句间重叠打分。"""
import re

_WORD = re.compile(r"[a-zA-Z0-9_+#.]+")
_CN = re.compile(r"[\u4e00-\u9fff]+")
_SENT_SPLIT = re.compile(r"(?<=[。！？；!?;\n])")

# 问句里的高频虚词/疑问词，构造关键词查询时删除
STOPWORDS = [
    "为什么", "是什么", "有什么", "有哪些", "怎么样", "怎么", "怎样", "哪些", "哪个", "哪种",
    "如何", "可以", "能否", "是不是", "是否", "分别", "以及", "还是", "一般", "大概", "通常",
    "主要", "这个", "那个", "这种", "那种", "这些", "那些", "它们", "他们", "一个", "一种",
    "时候", "情况下", "如果", "那么", "请", "一下", "介绍", "说明", "解释", "比较", "关系",
    "区别", "什么", "吗", "呢", "的", "了", "和", "与", "及", "在", "对", "中", "里", "把",
    "被", "让", "用", "去", "到", "从", "就", "都", "也", "还", "又", "很", "更", "最", "这",
    "那", "它", "其", "该", "此", "能", "会", "要", "有", "是", "为", "上", "下", "时", "后",
]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def tokenize(text: str) -> list[str]:
    """中文按字切二元组（bigram），英文数字按词切，不依赖额外分词库。"""
    text = text.lower()
    tokens = _WORD.findall(text)
    for seg in _CN.findall(text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def content_units(text: str) -> set[str]:
    """用于句子相关度打分：中文按单字，英文/数字按词。"""
    text = text.lower()
    units = set(_WORD.findall(text))
    for seg in _CN.findall(text):
        units.update(seg)
    return units


def extract_keywords(query: str) -> str:
    """去掉疑问词和虚词，抽出英文术语与中文实词短语，供多查询扩展使用。"""
    q = query.lower()
    for w in sorted(STOPWORDS, key=len, reverse=True):
        q = q.replace(w, " ")
    parts: list[str] = []
    for tok in _WORD.findall(q):
        if len(tok) >= 2 or tok.isdigit():
            parts.append(tok)
    for seg in _CN.findall(q):
        if len(seg) >= 2:
            parts.append(seg)
    # 去重并保持顺序
    seen: set[str] = set()
    out = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return " ".join(out)


def overlap_score(query: str, text: str) -> float:
    """查询与句子的词汇重合度：重合内容单元数 / 查询内容单元数。"""
    q = content_units(query)
    if not q:
        return 0.0
    t = content_units(text)
    return len(q & t) / len(q)