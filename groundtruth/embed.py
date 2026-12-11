"""Embedder-протокол и реализации.

- HashEmbedder: zero-dep, детерминированный хэш-векторизатор (слово+биграммы).
  Работает офлайн и в CI; качество — лексическое, но с BM25-фьюжн этого достаточно.
- SentenceTransformerEmbedder: настоящие dense-векторы, если пакет установлен (extra `embed`).
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[а-яёА-ЯЁa-zA-Z0-9-]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    toks = _TOKEN.findall((text or "").lower())
    toks += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]  # биграммы для порядка слов
    return toks


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Хэш-векторизатор: слова+биграммы+char-4-граммы -> blake2b -> индекс в фиксированной
    dim, L2-норма. Char-граммы дают морфологическую устойчивость («установка» ~ «установок»)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    @staticmethod
    def _features(text: str) -> list[str]:
        feats = tokenize(text)
        clean = re.sub(r"[^а-яa-z0-9]", "", text.lower())
        feats += [clean[i:i + 4] for i in range(max(len(clean) - 3, 0))]
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in self._features(text):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer  # lazy: extra

        self._model = SentenceTransformer(model)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(mode: str = "auto", st_model: str = "") -> Embedder:
    if mode in ("st", "auto"):
        try:
            return SentenceTransformerEmbedder(st_model or "paraphrase-multilingual-MiniLM-L12-v2")
        except ImportError:
            if mode == "st":
                raise
    return HashEmbedder()
