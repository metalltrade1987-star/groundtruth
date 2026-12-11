"""Хранилище документов: чанки + dense-векторы, персист на диск, dense/BM25-поиск."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .chunking import chunk_text
from .embed import tokenize


@dataclass
class Chunk:
    id: int
    doc: str
    text: str


class DocumentStore:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "index"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chunks: list[Chunk] = []
        self.vecs: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._bm25 = BM25()
        self._load()

    # ------------------------------------------------ persistence
    def _load(self) -> None:
        meta = self.dir / "chunks.json"
        vecs = self.dir / "vecs.npy"
        if meta.exists() and vecs.exists():
            self.chunks = [Chunk(**c) for c in json.loads(meta.read_text(encoding="utf-8"))]
            self.vecs = np.load(vecs)
        self._rebuild_bm25()

    def _save(self) -> None:
        (self.dir / "chunks.json").write_text(
            json.dumps([c.__dict__ for c in self.chunks], ensure_ascii=False), encoding="utf-8"
        )
        np.save(self.dir / "vecs.npy", self.vecs)

    def _rebuild_bm25(self) -> None:
        self._bm25.fit([tokenize(c.text) for c in self.chunks])

    # ------------------------------------------------ write
    def add_document(self, doc_id: str, text: str, embedder, size: int = 600, overlap: int = 120) -> list[Chunk]:
        pieces = chunk_text(text, size=size, overlap=overlap)
        added: list[Chunk] = []
        for piece in pieces:
            chunk = Chunk(id=len(self.chunks), doc=doc_id, text=piece)
            self.chunks.append(chunk)
            added.append(chunk)
        if added:
            self.vecs = np.vstack([self.vecs, embedder.embed([c.text for c in added])]) if self.vecs.size else embedder.embed([c.text for c in added])
            self._rebuild_bm25()
            self._save()
        return added

    # ------------------------------------------------ search
    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not len(self.chunks):
            return []
        sims = self.vecs @ (query_vec / max(np.linalg.norm(query_vec), 1e-9))
        order = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in order]

    def bm25_search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        ranked = self._bm25.top(tokenize(query), k)
        return [(self.chunks[i], s) for i, s in ranked]
