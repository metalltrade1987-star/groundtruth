"""Разбиение текста на чанки по предложениям с перекрытием."""
from __future__ import annotations

import re

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def chunk_text(text: str, size: int = 600, overlap: int = 120) -> list[str]:
    """Пакует предложения в чанки <= size символов, соседние чанки делят overlap символов."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for sent in sentences:
        if cur and cur_len + len(sent) + 1 > size:
            chunks.append(" ".join(cur))
            # перекрытие: хвост предыдущего чанка
            tail: list[str] = []
            tail_len = 0
            for s in reversed(cur):
                if tail_len + len(s) + 1 > overlap:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            cur = tail + [sent]
            cur_len = tail_len + len(sent)
        else:
            cur.append(sent)
            cur_len += len(sent) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks
