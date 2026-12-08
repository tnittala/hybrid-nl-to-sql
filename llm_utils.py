"""
Shared LLM utilities: cached call_llm with comprehensive logging.
Used by both starter.py and optimal.py.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

# ─── LLM Configuration (loaded from .env) ──────────────────────────────────

_project_root = Path(__file__).resolve().parent
_env_path = _project_root / ".env"
if _env_path.exists():
    with _env_path.open(encoding="utf-8") as _env_file:
        for _line in _env_file:
            if "=" in _line and not _line.lstrip().startswith("#"):
                _k, _v = _line.strip().split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

client = None
LLM_MODEL = os.environ.get("LLM_MODEL", "")


def _get_client():
    """Initialize only for API routes so the offline demo needs no credentials."""
    global client
    if client is None:
        missing = [key for key in ("LLM_API_KEY", "LLM_API_BASE", "LLM_MODEL")
                   if not os.environ.get(key)]
        if missing:
            raise RuntimeError("Configure " + ", ".join(missing)
                               + " in your environment or .env; see .env.example")
        from openai import OpenAI
        base_url = os.environ["LLM_API_BASE"].rstrip("/")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=base_url)
    return client

# ─── Cache ──────────────────────────────────────────────────────────────────

_CACHE_DIR = _project_root / "output"
_CACHE_PATH = _CACHE_DIR / "llm_cache.json"
_LOG_PATH = _CACHE_DIR / "llm_log.jsonl"

_cache = {}
if _CACHE_PATH.exists():
    _cache = json.load(open(_CACHE_PATH))


def _save_cache():
    _CACHE_DIR.mkdir(exist_ok=True)
    json.dump(_cache, open(_CACHE_PATH, "w"))


# ─── Stats ──────────────────────────────────────────────────────────────────

stats = {
    "calls": 0,
    "cache_hits": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "total_latency_ms": 0,
}


def print_stats():
    print(f"\n  LLM Stats:")
    print(f"    Calls: {stats['calls']}  (cache hits: {stats['cache_hits']})")
    print(f"    Input tokens:  {stats['input_tokens']:,}")
    print(f"    Output tokens: {stats['output_tokens']:,}")
    print(f"    Total tokens:  {stats['input_tokens'] + stats['output_tokens']:,}")
    if stats['calls'] - stats['cache_hits'] > 0:
        avg = stats['total_latency_ms'] / (stats['calls'] - stats['cache_hits'])
        print(f"    Avg latency:   {avg:.0f}ms")


# ─── Core ───────────────────────────────────────────────────────────────────


def call_llm(prompt: str, max_tokens: int = 1024, retry_429: bool = True) -> str:
    """
    Call the LLM with disk cache and comprehensive logging.
    Returns the raw LLM response text.
    """
    api_client = _get_client()
    cache_key = hashlib.md5((LLM_MODEL + prompt).encode()).hexdigest()

    if cache_key in _cache:
        stats["calls"] += 1
        stats["cache_hits"] += 1
        return _cache[cache_key]["response"]

    from openai import RateLimitError

    attempt = 0
    while True:
        # no sleep needed on paid tier
        t0 = time.time()
        try:
            response = api_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            break
        except RateLimitError:
            if not retry_429:
                raise RuntimeError("Received 429 Rate Limit error from LLM API")
            attempt += 1
            wait = min(2 ** attempt, 300)
            print(f"    429 (attempt {attempt}), waiting {wait}s...", flush=True)
            time.sleep(wait)
    latency_ms = (time.time() - t0) * 1000

    raw = response.choices[0].message.content
    usage = response.usage
    input_tok = usage.prompt_tokens if usage else 0
    output_tok = usage.completion_tokens if usage else 0

    stats["calls"] += 1
    stats["input_tokens"] += input_tok
    stats["output_tokens"] += output_tok
    stats["total_latency_ms"] += latency_ms

    # Save to cache
    entry = {
        "response": raw,
        "model": LLM_MODEL,
        "input_tokens": input_tok,
        "output_tokens": output_tok,
        "latency_ms": round(latency_ms, 1),
    }
    _cache[cache_key] = entry
    _save_cache()

    # Append to log
    _CACHE_DIR.mkdir(exist_ok=True)
    log_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": LLM_MODEL,
        "cache_key": cache_key,
        "prompt_len": len(prompt),
        "response_len": len(raw),
        "input_tokens": input_tok,
        "output_tokens": output_tok,
        "latency_ms": round(latency_ms, 1),
        "prompt_preview": prompt[:200],
        "response_preview": raw[:200],
    }
    with open(_LOG_PATH, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return raw


def clean_sql(sql: str) -> str:
    """Strip thinking tags, markdown fences, and whitespace from LLM output."""
    sql = sql.strip()
    sql = re.sub(r"<think>.*?</think>", "", sql, flags=re.DOTALL).strip()
    match = re.search(r"```(?:sql)?\s*(.*?)\s*```", sql, re.DOTALL)
    if match:
        sql = match.group(1)
    sql = sql.strip("`").strip()
    return sql
