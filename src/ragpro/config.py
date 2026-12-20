"""全局配置：路径、模型、检索参数与提示词，可用环境变量覆盖。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    """读取项目根目录 .env（若存在），不覆盖已设置的环境变量；避免额外依赖。"""
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv()

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = ROOT / ".index"
QA_PATH = DATA_DIR / "eval" / "qa.jsonl"
EVAL_DIR = ROOT / "eval" / "results"
FEEDBACK_PATH = DATA_DIR / "feedback.jsonl"

# 模型
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")

# 任何 OpenAI 兼容接口：DeepSeek、通义千问、硅基流动、Ollama 等
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# 父子分块：子块用于检索，父块用于给模型补全上下文
CHILD_MAX_CHARS = 180
CHILD_OVERLAP = 40
PARENT_CONTEXT_MAX_CHARS = 520

# 检索参数
TOP_K_EACH = 8            # 每一路每一查询保留的候选数
RERANK_POOL = 12          # 重排后用于展示/评估的候选数
TOP_K_RETRIEVE = 10       # 检索评估取前 10
TOP_N_RERANK = 4          # 最终送入大模型的上下文档数
RRF_K = 60

# 上下文压缩与 MMR 多样性选择
COMPRESS_MAX_CHARS = 220
MMR_LAMBDA = 0.7

# 检索结果缓存
CACHE_SIZE = 128

# 低置信拒答：仅在使用 cross-encoder 重排（分数为 sigmoid 后的 0~1）时生效。
# 0 表示关闭；默认 0.20 来自 eval/calibrate_abstain.py 标定（60 条有答案零误拒、40 条无答案题 28 条被阈值挡住），
# 未挡住的无答案题由真实 LLM 按 System Prompt 主动拒答（120 条真实抽样中无答案题 40/40 拒答）。
ABSTAIN_MIN_SCORE = float(os.getenv("ABSTAIN_MIN_SCORE", "0.20"))

SYSTEM_PROMPT = (
    "你是一个计算机专业课程的答疑助手。请只根据下面给出的参考资料回答问题，"
    "不要编造资料里没有的内容。如果资料不足以回答，请直接说“根据现有资料无法回答”。"
    "回答时在引用到的句子后用 [编号] 标注来源，语言简洁准确。"
    "如果用户问题依赖上文，请结合给出的检索改写后的完整问题理解指代。"
)


def build_prompt(question: str, contexts: list[dict], standalone: str | None = None) -> list[dict]:
    """拼装 OpenAI 兼容格式的消息；contexts 为压缩后的参考片段列表。"""
    blocks = []
    for i, c in enumerate(contexts, 1):
        blocks.append(f"[{i}] 《{c['title']}》· {c['section']}\n{c['text']}")
    user = "参考资料：\n" + "\n\n".join(blocks)
    if standalone and standalone != question:
        user += f"\n\n结合上文改写后的完整问题：{standalone}"
    user += f"\n\n用户问题：{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]