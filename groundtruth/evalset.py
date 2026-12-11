"""Eval-модуль: golden-датасет, метрики качества, LLM-as-judge, отчёт JSON.

Метрики:
- retrieval_recall@k: доля ожидаемых документов, попавших в top-k выдачи
- answer_hit: доля ключевых слов эталонного ответа, найденных в ответе модели
- faithfulness: 0/1 оценка «ответ опирается только на контекст» через LLM-судью
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .llm import FakeLLM, LLMClient
from .rag import answer_question
from .retrieval import hybrid_search
from .store import DocumentStore

JUDGE_PROMPT = (
    "Ты строгий судья. Ответ должен опираться ТОЛЬКО на контекст, без выдумок.\n\n"
    "Контекст:\n{context}\n\nВопрос: {question}\n\nОтвет: {answer}\n\n"
    "Верни только 1 (faithful) или 0 (не опирается/выдумка)."
)


@dataclass
class EvalCase:
    question: str
    expected_docs: list[str]
    answer_keywords: list[str]


@dataclass
class EvalReport:
    cases: list[dict] = field(default_factory=list)
    retrieval_recall: float = 0.0
    answer_hit: float = 0.0
    faithfulness: float = 0.0
    n: int = 0

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "retrieval_recall": round(self.retrieval_recall, 3),
            "answer_hit": round(self.answer_hit, 3),
            "faithfulness": round(self.faithfulness, 3),
            "cases": self.cases,
        }


def load_golden(path: Path) -> list[EvalCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**c) for c in data["cases"]]


def run_eval(store: DocumentStore, embedder, llm: LLMClient | FakeLLM, golden: list[EvalCase], k: int = 5) -> EvalReport:
    report = EvalReport()
    for case in golden:
        results = hybrid_search(store, embedder, case.question, k=k)
        retrieved_docs = {r.doc for r in results}
        recall = len(retrieved_docs & set(case.expected_docs)) / len(case.expected_docs)

        answer = answer_question(store, embedder, llm, case.question, k=k)
        ans = answer.text.lower()
        hits = sum(1 for kw in case.answer_keywords if kw.lower() in ans)
        answer_hit = hits / len(case.answer_keywords) if case.answer_keywords else 1.0

        context = "\n\n".join(f"[{i + 1}] {r.text}" for i, r in enumerate(results))
        verdict = llm.chat([{"role": "user", "content": JUDGE_PROMPT.format(context=context, question=case.question, answer=answer.text)}])
        faithful = 1.0 if verdict.get("text", "").strip().startswith("1") else 0.0

        report.cases.append(
            {
                "question": case.question,
                "recall@k": round(recall, 2),
                "answer_hit": round(answer_hit, 2),
                "faithful": int(faithful),
            }
        )
        report.retrieval_recall += recall
        report.answer_hit += answer_hit
        report.faithfulness += faithful
        report.n += 1

    if report.n:
        report.retrieval_recall /= report.n
        report.answer_hit /= report.n
        report.faithfulness /= report.n
    return report


def save_report(report: EvalReport, path: Path) -> None:
    Path(path).write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
