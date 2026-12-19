"""FastAPI 服务：多轮会话 SSE 流式问答、学科过滤、反馈与运行统计。"""
import asyncio
import json
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ragpro import config
from ragpro.pipeline import RAGPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="进阶版课程资料 RAG 问答助手")
pipe: RAGPipeline | None = None
_pipe_lock = threading.Lock()

SESSIONS: dict[str, list[str]] = {}
SESSION_LOCK = threading.Lock()
MAX_HISTORY = 4

REQUEST_LOG: list[dict] = []
LOG_LOCK = threading.Lock()
FEEDBACK_COUNTS = Counter()
FEEDBACK_LOCK = threading.Lock()


def get_pipe() -> RAGPipeline:
    global pipe
    if pipe is None:
        with _pipe_lock:
            if pipe is None:
                pipe = RAGPipeline()
    return pipe


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    p = get_pipe()
    return {
        "status": "ok",
        **p.summary(),
        "llm_enabled": bool(config.LLM_API_KEY),
        "llm_model": config.LLM_MODEL if config.LLM_API_KEY else "extractive-demo",
        "cache": p.cache.stats(),
    }


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: str | None = Field(default=None, max_length=64)
    mode: str = Field(default="hybrid", pattern="^(dense|bm25|hybrid)$")
    subject: str | None = Field(default=None, max_length=16)
    use_rewrite: bool = True
    use_multi_query: bool = True
    use_rerank: bool = True
    use_parent: bool = True
    use_compress: bool = True
    use_mmr: bool = True
    top_n: int = Field(default=config.TOP_N_RERANK, ge=1, le=8)


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    rating: int = Field(ge=-1, le=1)
    comment: str = Field(default="", max_length=500)


class ResetRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _get_history(sid: str) -> list[str]:
    with SESSION_LOCK:
        return list(SESSIONS.get(sid, []))


def _append_history(sid: str, standalone: str) -> None:
    with SESSION_LOCK:
        hist = SESSIONS.setdefault(sid, [])
        if not hist or hist[-1] != standalone:
            hist.append(standalone)
        if len(hist) > MAX_HISTORY:
            del hist[:-MAX_HISTORY]
        if len(SESSIONS) > 500:
            for key in list(SESSIONS)[:50]:
                if key != sid:
                    SESSIONS.pop(key, None)


def _log_request(entry: dict) -> None:
    with LOG_LOCK:
        REQUEST_LOG.append(entry)
        if len(REQUEST_LOG) > 500:
            del REQUEST_LOG[:-500]


@app.post("/api/chat")
async def chat(req: ChatRequest):
    q = req.question.strip()
    p = get_pipe()
    sid = req.session_id or uuid.uuid4().hex[:12]
    request_id = uuid.uuid4().hex[:12]
    history = _get_history(sid)
    subject = None if (not req.subject or req.subject == "all") else req.subject
    if subject is not None and subject not in p.retriever.subject_indices:
        subject = "__unknown__"  # allowed_indices 返回空列表，回答“没有匹配资料”

    kwargs = dict(
        mode=req.mode,
        subject=subject,
        use_rewrite=req.use_rewrite,
        use_multi_query=req.use_multi_query,
        use_rerank=req.use_rerank,
        use_parent=req.use_parent,
        use_compress=req.use_compress,
        use_mmr=req.use_mmr,
        top_n=req.top_n,
    )

    async def event_stream():
        t0 = time.perf_counter()
        yield sse({"type": "start", "request_id": request_id, "session_id": sid})
        standalone = q
        stats: dict = {}
        gen = p.answer(q, history=history, **kwargs)
        try:
            while True:
                ev = await asyncio.to_thread(next, gen, None)
                if ev is None:
                    break
                if ev["type"] == "citations":
                    stats = ev["stats"]
                    standalone = stats.get("standalone", q)
                    ev["request_id"] = request_id
                elif ev["type"] == "done":
                    ev["request_id"] = request_id
                    ev["stats"]["wall_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    _append_history(sid, standalone)
                    _log_request(
                        {
                            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "request_id": request_id,
                            "session_id": sid,
                            "question": q,
                            "standalone": standalone,
                            "rewritten": bool(stats.get("rewritten")),
                            "mode": req.mode,
                            "candidates": stats.get("candidates", 0),
                            "total_ms": ev["stats"].get("total_ms", 0),
                            "wall_ms": ev["stats"].get("wall_ms", 0),
                            "cache_hit": bool(stats.get("cache_hit")),
                            "time_to_first_answer_ms": round((time.perf_counter() - t0) * 1000, 2),
                        }
                    )
                yield sse(ev)
        except Exception as exc:  # 避免流中途异常导致前端无提示
            yield sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    if req.rating not in (-1, 1):
        return {"ok": False, "message": "rating 只能是 1 或 -1"}
    row = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "request_id": req.request_id,
        "rating": req.rating,
        "comment": req.comment,
    }
    with FEEDBACK_LOCK:
        with config.FEEDBACK_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        FEEDBACK_COUNTS["positive" if req.rating == 1 else "negative"] += 1
        counts = dict(FEEDBACK_COUNTS)
    return {"ok": True, **counts}


@app.post("/api/reset")
def reset(req: ResetRequest):
    with SESSION_LOCK:
        SESSIONS.pop(req.session_id, None)
    return {"ok": True}


@app.get("/api/stats")
def stats():
    p = get_pipe()
    with LOG_LOCK:
        logs = list(REQUEST_LOG)
    lat = sorted(x["total_ms"] for x in logs)
    def pct(ps: list[float], q: float) -> float:
        if not ps:
            return 0.0
        k = min(len(ps) - 1, max(0, int(round((len(ps) - 1) * q))))
        return round(ps[k], 2)
    with FEEDBACK_LOCK:
        fb = dict(FEEDBACK_COUNTS)
    return {
        "index": p.summary(),
        "cache": p.cache.stats(),
        "requests": {
            "count": len(logs),
            "avg_ms": round(sum(lat) / len(lat), 2) if lat else 0.0,
            "p50_ms": pct(lat, 0.5),
            "p95_ms": pct(lat, 0.95),
            "cache_hits": sum(1 for x in logs if x["cache_hit"]),
            "rewritten": sum(1 for x in logs if x["rewritten"]),
        },
        "feedback": {"positive": fb.get("positive", 0), "negative": fb.get("negative", 0)},
        "last_requests": logs[-5:],
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")