"""Paths, model names and endpoint settings.

Secrets are read from the environment or from ``pipeline/.env`` (never from code).
Every setting can be overridden with an environment variable of the same name.
"""
from __future__ import annotations

import os
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent          # gene403/pipeline
PROJECT_DIR = PIPELINE_DIR.parent                              # gene403


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv(PIPELINE_DIR / ".env")


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


CORPUS_DIR = Path(env("CAMO_CORPUS_DIR", str(PROJECT_DIR / "corpus")))
SCHEMA_PATH = Path(env("CAMO_SCHEMA", str(PIPELINE_DIR / "schema" / "causalmosaic.yaml")))
DATA_DIR = PIPELINE_DIR / "data"
CACHE_DIR = Path(env("CAMO_CACHE_DIR", str(PIPELINE_DIR / ".cache")))
RUNS_DIR = Path(env("CAMO_RUNS_DIR", str(PIPELINE_DIR / "runs")))

BRINE_URL = env("BRINE_URL", "https://brine.sharcnet.ca").rstrip("/")
BRINE_API_KEY = os.environ.get("BRINE_API_KEY", "")

# The extractor and the judge come from different model families on purpose:
# a judge tends to favour output from its own family (self-enhancement bias, Zheng et al. 2023).
EXTRACT_MODEL = env("CAMO_EXTRACT_MODEL", "Qwen3.8-27B")
JUDGE_MODEL = env("CAMO_JUDGE_MODEL", "DeepSeek-V4-Flash-0731")
EMBED_MODEL = env("CAMO_EMBED_MODEL", "qwen3-embed")

CONCURRENCY = int(env("CAMO_CONCURRENCY", "4"))
CHUNK_TOKENS = int(env("CAMO_CHUNK_TOKENS", "2200"))          # finding sentences (design B) and generic
A_CHUNK_TOKENS = int(env("CAMO_A_CHUNK_TOKENS", "700"))       # design A writes full claims, so smaller chunks
CAMO_VERSION = "0.10.0"
PROJECT_NAME = "GENE 403 ECO-01: From FACETS to CAMO"
