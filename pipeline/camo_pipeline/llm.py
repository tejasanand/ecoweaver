"""Client for Brine (SHARCNET's LiteLLM endpoint, OpenAI-compatible).

* ``chat_json`` asks for JSON that must match a JSON Schema. Brine's vLLM backend
  enforces the schema while decoding, so the answer always parses.
* Every answer is cached on disk, keyed by model + messages + settings, so a re-run
  costs nothing and gives the same graph. Pass ``cache_tag`` to force a fresh sample
  (used by the stability check).
* Token use is counted per stage so the report can show cost per paper.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx
import numpy as np

from . import config

_lock = threading.Lock()
USAGE: Dict[str, Dict[str, int]] = defaultdict(lambda: {"calls": 0, "cached": 0, "prompt": 0, "completion": 0, "dropped": 0})


class LLMError(RuntimeError):
    pass


def _client() -> httpx.Client:
    if not config.BRINE_API_KEY:
        raise LLMError("BRINE_API_KEY is not set. Put it in pipeline/.env or the environment.")
    return httpx.Client(
        base_url=config.BRINE_URL,
        headers={"Authorization": f"Bearer {config.BRINE_API_KEY}"},
        timeout=httpx.Timeout(300.0, connect=20.0),
    )


_local = threading.local()


def client() -> httpx.Client:
    if getattr(_local, "client", None) is None:
        _local.client = _client()
    return _local.client


def _cache_path(key: str) -> Path:
    d = config.CACHE_DIR / "llm" / key[:2]
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def _post(path: str, payload: dict, retries: int = 5) -> dict:
    delay = 4.0
    last = None
    for attempt in range(retries):
        try:
            r = client().post(path, json=payload)
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}: {r.text[:200]}"
            else:
                r.raise_for_status()
                return r.json()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last = repr(exc)
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"{exc.response.status_code}: {exc.response.text[:400]}") from exc
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise LLMError(f"gave up after {retries} attempts: {last}")


def chat_json(
    messages: List[Dict[str, str]],
    schema: Dict[str, Any],
    *,
    stage: str,
    model: Optional[str] = None,
    max_tokens: int = 4000,
    temperature: float = 0.0,
    cache: bool = True,
    cache_tag: str = "",
) -> Dict[str, Any]:
    """Return the parsed JSON answer. Raises LLMError if the endpoint fails."""
    model = model or config.EXTRACT_MODEL
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "answer", "strict": True, "schema": schema}},
    }
    key = hashlib.sha256(json.dumps([payload, cache_tag], sort_keys=True).encode()).hexdigest()
    path = _cache_path(key)
    if cache and path.exists():
        data = json.loads(path.read_text())
        with _lock:
            USAGE[stage]["cached"] += 1
            USAGE[stage]["prompt"] += data["usage"].get("prompt_tokens", 0)
            USAGE[stage]["completion"] += data["usage"].get("completion_tokens", 0)
        return data["answer"]

    if os.environ.get("CAMO_OFFLINE") == "1":
        raise LLMError("CAMO_OFFLINE=1 and this answer is not cached")
    raw = _post("/v1/chat/completions", payload)
    choice = raw["choices"][0]
    text = choice["message"].get("content") or ""
    usage = raw.get("usage") or {}
    try:
        answer = json.loads(text)
    except json.JSONDecodeError as exc:
        # Output was cut off at max_tokens; keep what parsed by asking the caller to split the work.
        raise LLMError(f"unparseable JSON (finish_reason={choice.get('finish_reason')}): {text[-200:]}") from exc
    with _lock:
        USAGE[stage]["calls"] += 1
        USAGE[stage]["prompt"] += usage.get("prompt_tokens", 0)
        USAGE[stage]["completion"] += usage.get("completion_tokens", 0)
    if cache:
        path.write_text(json.dumps({"answer": answer, "usage": usage, "model": model,
                                    "finish_reason": choice.get("finish_reason")}))
    return answer


# ---------------------------------------------------------------------------------------- embeddings
class EmbeddingStore:
    """Embeddings for short strings (node names), cached in SQLite."""

    def __init__(self, model: Optional[str] = None):
        self.model = model or config.EMBED_MODEL
        db = config.CACHE_DIR / "embeddings.sqlite"
        db.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
        self.mem: Dict[str, np.ndarray] = {}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{text}".encode()).hexdigest()

    def get(self, texts: Sequence[str]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        missing: List[str] = []
        for t in dict.fromkeys(texts):
            if t in self.mem:
                out[t] = self.mem[t]
                continue
            row = self.conn.execute("SELECT v FROM emb WHERE k=?", (self._key(t),)).fetchone()
            if row:
                v = np.frombuffer(row[0], dtype=np.float32)
                self.mem[t] = out[t] = v
            else:
                missing.append(t)
        if missing and os.environ.get("CAMO_OFFLINE") == "1":
            raise LLMError(f"CAMO_OFFLINE=1 and {len(missing)} embeddings are not cached, "
                           f"e.g. {missing[0]!r}")
        for i in range(0, len(missing), 64):
            batch = missing[i:i + 64]
            raw = _post("/v1/embeddings", {"model": self.model, "input": batch})
            for t, item in zip(batch, raw["data"]):
                v = np.asarray(item["embedding"], dtype=np.float32)
                v = v / (np.linalg.norm(v) or 1.0)
                self.conn.execute("INSERT OR REPLACE INTO emb VALUES (?,?)", (self._key(t), v.tobytes()))
                self.mem[t] = out[t] = v
            self.conn.commit()
        return out


def note_dropped(stage: str, n: int = 1) -> None:
    """Record work lost to an endpoint failure, so a run can never lose claims silently."""
    with _lock:
        USAGE[stage]["dropped"] += n


def usage_summary() -> Dict[str, Dict[str, int]]:
    with _lock:
        return {k: dict(v) for k, v in USAGE.items()}


def reset_usage() -> None:
    with _lock:
        USAGE.clear()
