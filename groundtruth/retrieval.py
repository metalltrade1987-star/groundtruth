"""Гибридный retrieval: dense + BM25 -> RRF-фьюжн -> опциональный LLM-rerank."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .store import DocumentStore

RRF_K = 60


@dataclass
class Retrieved:
    chunk_id: int
    doc: str
    text: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None


def hybrid_search(
    store: DocumentStore,
    embedder,
    query: str,
    k: int = 5,
    pool: int | None = None,
) -> list[Retrieved]:
    """Возвращает top-k чанков, объединённых reciprocal rank fusion двух методов."""
    pool = pool or max(k * 4, 10)
    dense = store.dense_search(embedder.embed([query])[0], pool)
    bm25 = store.bm25_search(query, pool)

    fused: dict[int, dict] = {}
    for rank, (chunk, score) in enumerate(dense):
        item = fused.setdefault(chunk.id, {"chunk": chunk, "score": 0.0, "dense": None, "bm25": None})
        item["score"] += 1.0 / (RRF_K + rank + 1)
        item["dense"] = score
    for rank, (chunk, score) in enumerate(bm25):
        item = fused.setdefault(chunk.id, {"chunk": chunk, "score": 0.0, "dense": None, "bm25": None})
        item["score"] += 1.0 / (RRF_K + rank + 1)
        item["bm25"] = score

    ranked = sorted(fused.values(), key=lambda x: -x["score"])[:k]
    return [
        Retrieved(
            chunk_id=r["chunk"].id,
            doc=r["chunk"].doc,
            text=r["chunk"].text,
            score=round(r["score"], 5),
            dense_score=r["dense"],
            bm25_score=r["bm25"],
        )
        for r in ranked
    ]


def rerank_with_llm(llm, query: str, results: list[Retrieved]) -> list[Retrieved]:
    """LLM-rerank: просим модель вернуть номера сниппетов в порядке релевантности."""
    if len(results) <= 1:
        return results
    context = "\n\n".join(f"[{i + 1}] {r.text}" for i, r in enumerate(results))
    prompt = (
        "Запрос: " + query + "\n\nСниппеты:\n" + context +
        "\n\nВерни ТОЛЬКО номера сниппетов, отсортированные по релевантности запросу, через запятую."
    )
    reply = llm.chat([{"role": "user", "content": prompt}]).get("text", "")
    order = [int(x) for x in re.findall(r"\d+", reply) if 1 <= int(x) <= len(results)]
    if sorted(order) == list(range(1, len(results) + 1)):
        return [results[i - 1] for i in order] + [r for i, r in enumerate(results, 1) if i not in order]
    return results
