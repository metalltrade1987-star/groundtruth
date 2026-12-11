"""RAG-пайплайн: вопрос -> гибридный поиск -> prompt с цитатами -> ответ + источники."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .llm import FakeLLM, LLMClient
from .retrieval import Retrieved, hybrid_search, rerank_with_llm
from .store import DocumentStore

SYSTEM = (
    "Ты — ассистент по технической документации. Отвечай ТОЛЬКО на основе переданного контекста. "
    "Цитируй источники в формате [1], [2] по номерам сниппетов контекста. "
    "Если в контексте нет ответа — так и скажи."
)


@dataclass
class Source:
    n: int
    doc: str
    chunk_id: int
    snippet: str
    score: float


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source] = field(default_factory=list)
    citations: list[int] = field(default_factory=list)
    latency_ms: int = 0
    tokens: int | None = None


def build_context(results: list[Retrieved]) -> str:
    return "\n\n".join(f"[{i + 1}] ({r.doc}) {r.text}" for i, r in enumerate(results))


def answer_question(
    store: DocumentStore,
    embedder,
    llm: LLMClient | FakeLLM,
    question: str,
    k: int = 5,
    rerank: bool = False,
) -> Answer:
    t0 = time.monotonic()
    results = hybrid_search(store, embedder, question, k=k)
    if rerank and results:
        results = rerank_with_llm(llm, question, results)
    if not results:
        return Answer(question=question, text="В индексе нет документов.", latency_ms=int((time.monotonic() - t0) * 1000))

    reply = llm.chat(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Контекст:\n{build_context(results)}\n\nВопрос: {question}\n\nОтвет с цитатами:"},
        ]
    )
    text = reply.get("text", "")
    citations = sorted({int(m) for m in re.findall(r"\[(\d+)\]", text) if 1 <= int(m) <= len(results)})
    sources = [
        Source(n=i + 1, doc=r.doc, chunk_id=r.chunk_id, snippet=r.text[:300], score=r.score)
        for i, r in enumerate(results)
    ]
    return Answer(
        question=question,
        text=text,
        sources=sources,
        citations=citations,
        latency_ms=int((time.monotonic() - t0) * 1000),
        tokens=reply.get("tokens"),
    )
