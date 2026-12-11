"""Конфигурация из переменных окружения (префикс GT_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("GT_DATA_DIR", str(REPO_ROOT / ".data"))))
    # embedder: hash | st | auto (auto = st, если sentence-transformers установлен, иначе hash)
    embedder: str = field(default_factory=lambda: os.environ.get("GT_EMBEDDER", "auto"))
    st_model: str = field(default_factory=lambda: os.environ.get("GT_ST_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"))
    # LLM-бэкенд: OpenAI-совместимый API (Strata / Ollama / любой)
    llm_base_url: str = field(default_factory=lambda: os.environ.get("GT_LLM_BASE_URL", "http://127.0.0.1:8080/v1"))
    llm_model: str = field(default_factory=lambda: os.environ.get("GT_LLM_MODEL", "qwen4-35b-a3b-ud-q4_k_xl"))
    llm_api_key: str = field(default_factory=lambda: os.environ.get("GT_LLM_API_KEY", "local"))
    # GT_FAKE=1 — детерминированные fake-бэкенды (тесты, CI)
    fake: bool = field(default_factory=lambda: os.environ.get("GT_FAKE", "") == "1")
    k: int = field(default_factory=lambda: int(os.environ.get("GT_K", "5")))
    rerank: bool = field(default_factory=lambda: os.environ.get("GT_RERANK", "0") == "1")
    golden_path: Path = field(default_factory=lambda: Path(os.environ.get("GT_GOLDEN", str(REPO_ROOT / "goldens" / "golden.json"))))
