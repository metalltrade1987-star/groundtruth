# GroundTruth — RAG-сервис с измеримым качеством

[![CI](https://github.com/metalltrade1987-star/groundtruth/actions/workflows/ci.yml/badge.svg)](https://github.com/metalltrade1987-star/groundtruth/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![FastAPI](https://img.shields.io/badge/FastAPI-service-009688)
![Local-first](https://img.shields.io/badge/100%25-local-orange)

Обычных RAG-демо на рынке много. Проблема: никто не измеряет, *насколько хорошо*
они отвечают. GroundTruth — это RAG-сервис, у которого качество — часть API:

- **гибридный поиск** (dense + BM25 → RRF-фьюжн) с опциональным LLM-rerank;
- **ответы с цитатами** `[1], [2]` и структурированными источниками;
- **eval-модуль**: golden-датасет, метрики retrieval recall@k / answer-hit /
  faithfulness (LLM-as-judge), отчёт JSON;
- **CI-гейт**: при регрессии качества пайплайн падает красным;
- **наблюдаемость**: sqlite-трейс каждого запроса (latency, токены, источники)
  и дашборд.

Всё работает **полностью локально**: LLM-бэкенд — любой OpenAI-совместимый
endpoint (проверено на домашнем Strata: Qwen 35B MoE, 80–100 tok/s),
embedder — zero-dep хэш-векторизатор по умолчанию или sentence-transformers.

## Архитектура

```
                        ┌──────────────────────────────┐
  POST /query ─────────▶│  RAG pipeline                │
                        │  1. hybrid search            │
                        │     dense (embedder) ─┐      │
                        │     BM25 Okapi       ─┴─ RRF │
                        │  2. LLM-rerank (опц.)        │
                        │  3. prompt + нумерованные    │
                        │     сниппеты → LLM           │
                        │  4. ответ + цитаты [n]       │
                        └──────────┬───────────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
  OpenAI-совместимый        DocumentStore              Tracer (sqlite)
  LLM (Strata/Ollama)       chunks + vecs.npy +        latency, tokens,
                            BM25-индекс                sources → дашборд

  POST /eval ─▶ golden.json ─▶ метрики + LLM-судья ─▶ eval_latest.json
                                        │
  CI (GitHub Actions): pytest + eval_gate (пороги метрик)
```

## Быстрый старт

```bash
pip install -r requirements.txt
python tools/make_demo_docs.py            # демо-корпус + golden-датасет
python -m groundtruth.app                 # http://127.0.0.1:8100
```

Или через Docker:

```bash
docker compose up --build                 # сервис на :8100, данные в volume
```

Индексация и вопрос (LLM-бэкенд настраивается env `GT_LLM_BASE_URL` / `GT_LLM_MODEL`,
по умолчанию — локальный Strata `http://127.0.0.1:8080/v1`):

```bash
curl -X POST :8100/ingest -d '{"path":"docs/ventspec.md"}'
curl -X POST :8100/ingest -d '{"path":"docs/demo_spec.pdf"}'   # PDF поддерживаются
curl -X POST :8100/query  -d '{"question":"Сколько клапанов 245645-002?"}'
```

Дашборд на `/` показывает health, последний eval-отчёт и трейсы запросов,
а также форму вопроса — можно проверять качество без терминала.

## API

| Метод | Что делает |
|---|---|
| `POST /ingest` | индексирует документ (`path` .md/.txt/.pdf или `text`) |
| `POST /query` | ответ с цитатами + sources + trace_id |
| `POST /eval` | прогон golden-датасета, метрики, LLM-судья |
| `GET /eval/latest` | последний сохранённый отчёт |
| `GET /traces` | трейсы запросов |
| `GET /health` | состояние LLM, embedder, размер индекса |

## Eval: качество как контракт

Golden-датасет (`goldens/golden.json`) — вопросы с ожидаемыми документами-
источниками и ключевыми словами ответа. На каждом прогоне считаются:

| Метрика | Смысл |
|---|---|
| `retrieval_recall@k` | доля нужных документов в top-k выдачи |
| `answer_hit` | доля ключевых слов эталона в ответе модели |
| `faithfulness` | 0/1 «ответ опирается только на контекст» (LLM-as-judge) |

Живой прогон на локальной Qwen 35B (demo-корпус вентиляции): **recall@k 1.0,
answer_hit 1.0, faithfulness 1.0** по 6 кейсам. `tools/eval_gate.py` в CI
прогоняет eval с детерминированными fake-бэкендами и падает при регрессии —
то есть качество поиска/ответов защищено тестами, как юнит-тесты.

## Наблюдаемость

Каждый `/query` пишет трейс: время, латентность, токены, число источников.
Дашборд (`GET /`) — поверх `/traces`, `/eval/latest`, `/health`. Хранилище —
sqlite, без внешних зависимостей.

## Конфигурация (env)

| Переменная | Дефолт | Смысл |
|---|---|---|
| `GT_LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-совместимый endpoint |
| `GT_LLM_MODEL` | `qwen4-35b-a3b-ud-q4_k_xl` | имя модели |
| `GT_EMBEDDER` | `auto` | `hash` / `st` (sentence-transformers) / `auto` |
| `GT_FAKE` | — | `1` = детерминированные fake-бэкенды (тесты, CI) |
| `GT_RERANK` | `0` | `1` = LLM-rerank выдачи |
| `GT_DATA_DIR` | `.data` | индекс, трейсы, отчёты |

## Ограничения

- Hash-embedder — лексический по качеству; для продакшена ставьте extra `embed`
  (sentence-transformers) или Ollama-эмбеддинги — протокол `Embedder` позволяет
- LLM-rerank добавляет задержку — выключен по умолчанию
- Eval-судья на 7B-class моделях может ошибаться; для строгого продакшена —
  крупная модель или человеческая выборка
- Docker-образ собран по стандарту, но на машине разработки Docker отсутствует —
  не проверялся локально (честно помечено)

## Стек и место в портфолио

Python 3.10+, FastAPI, numpy, httpx, sqlite. Лицензия MIT.

Часть серии проектов по локальному ИИ:
[local-llm-bench](https://github.com/metalltrade1987-star/local-llm-bench) (бенчмарк
35B MoE на RTX 3060) и [ventspec-mcp](https://github.com/metalltrade1987-star/ventspec-mcp)
(MCP-сервер для проектной документации). GroundTruth закрывает «продакшн-контур»:
API + оценка качества + наблюдаемость + CI-гейт.
