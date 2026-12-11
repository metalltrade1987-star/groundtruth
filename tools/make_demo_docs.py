"""Генерация демо-корпуса и golden-датасета для eval."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VENTSPEC = """# Спецификация вентиляционного оборудования

Объект: офисное здание, блок вентиляции.

## Перечень оборудования

Приточная установка В1 1000 | 2 | шт.
Вентиляционная установка В2 2000 | 1 | шт.
Клапан воздушный 245645-002 | 4 | шт.
Воздуховод круглый 125 мм | 350 | м.
Фильтр угольный ФМК-10 | 3 | шт.

## Общие указания

Монтаж вентиляции выполнять согласно СП 60.13330.2020.
Приточная установка В1 должна обеспечивать подачу 5000 м3/ч.
Шумность работающих установок не более 45 дБА.
"""

NOTES = """# Рекомендации по эксплуатации

Фильтр угольный ФМК-10 очищать или заменять один раз в 6 месяцев.
Проверку ремней привода установки В1 выполнять ежеквартально.
Удаленный мониторинг давления в воздуховодах рекомендован для системы В2.
"""

GOLDEN = {
    "cases": [
        {
            "question": "Сколько приточных установок В1 1000 предусмотрено проектом?",
            "expected_docs": ["ventspec"],
            "answer_keywords": ["2"],
        },
        {
            "question": "Какая производительность у установки В1?",
            "expected_docs": ["ventspec"],
            "answer_keywords": ["5000"],
        },
        {
            "question": "Сколько нужно клапанов воздушных 245645-002?",
            "expected_docs": ["ventspec"],
            "answer_keywords": ["4"],
        },
        {
            "question": "Согласно какому СП выполняется монтаж вентиляции?",
            "expected_docs": ["ventspec"],
            "answer_keywords": ["60.13330.2020"],
        },
        {
            "question": "Какой предельный уровень шума для работающих установок?",
            "expected_docs": ["ventspec"],
            "answer_keywords": ["45"],
        },
        {
            "question": "Как часто очищать фильтр угольный ФМК-10?",
            "expected_docs": ["notes"],
            "answer_keywords": ["6 месяцев"],
        },
    ]
}


def main() -> None:
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "ventspec.md").write_text(VENTSPEC, encoding="utf-8")
    (docs / "notes.md").write_text(NOTES, encoding="utf-8")
    goldens = ROOT / "goldens"
    goldens.mkdir(exist_ok=True)
    (goldens / "golden.json").write_text(json.dumps(GOLDEN, ensure_ascii=False, indent=2), encoding="utf-8")
    print("записаны:", docs / "ventspec.md", docs / "notes.md", goldens / "golden.json")


if __name__ == "__main__":
    main()
