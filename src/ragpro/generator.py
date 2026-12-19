"""答案生成：OpenAI 兼容接口流式输出；未配置 LLM_API_KEY 时退化为离线抽取式演示。"""
import json
from typing import Iterator

import httpx

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, build_prompt
from .textutil import overlap_score, split_sentences


def stream_llm(messages: list[dict], timeout: float = 60.0) -> Iterator[str]:
    url = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": LLM_MODEL, "messages": messages, "stream": True, "temperature": 0.2}
    with httpx.stream("POST", url, headers=headers, json=payload, timeout=timeout) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
            if delta:
                yield delta


def stream_extractive(question: str, contexts: list[dict]) -> Iterator[str]:
    """离线兜底：从压缩后的上下文中抽取与问题最相关的 2 句话/片段并附引用编号。"""
    yield "【离线演示模式】未配置 LLM_API_KEY，以下为检索到的原文要点：\n\n"
    picked = []
    for i, c in enumerate(contexts[:3], 1):
        sents = split_sentences(c["text"])
        sents.sort(key=lambda s: -overlap_score(question, s))
        for s in sents[:1] or [c["text"][:120]]:
            picked.append(f"- {s} [{i}]")
    out = "\n".join(picked) + "\n\n配置 LLM_API_KEY 后将由大模型基于这些资料生成完整回答。"
    for i in range(0, len(out), 8):
        yield out[i : i + 8]


def stream_answer(question: str, contexts: list[dict], standalone: str | None = None) -> Iterator[str]:
    if LLM_API_KEY:
        yield from stream_llm(build_prompt(question, contexts, standalone))
    else:
        yield from stream_extractive(standalone or question, contexts)