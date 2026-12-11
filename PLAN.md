# GroundTruth — план разработки

**Идея**: RAG-сервис с измеримым качеством: гибридный поиск + цитаты + eval-модуль
(метрики и CI-гейт) + наблюдаемость (трейсы) + продакшн-обвязка (FastAPI, Docker, CI).
Покрывает ядро вакансий «LLM/AI engineer»: RAG, hybrid search, reranking, evaluation,
observability, Docker/CI, продакшн-API.

**Окружение (проверено 11.12.2026)**: Python 3.12; LLM-бэкенд — локальный Strata
(`http://127.0.0.1:8080/v1`, модель `qwen4-35b-a3b-ud-q4_k_xl`, OpenAI-совместимый API,
embeddings НЕ поддерживает); Ollama/Docker/torch на машине нет → ядро без новых
зависимостей (numpy + fastapi + httpx — уже стоят), embedder плагируемый.

## Определение готовности каждого пункта

### 0. Каркас
- [x] Репозиторий `groundtruth`, структура пакетов, `requirements.txt`, `pyproject.toml`, PLAN.md
- DoD: `python -c "import groundtruth"` работает, git init готов

### 1. Индексация
- [x] `chunking.py` — разбиение текста на чанки с перекрытием
- [x] `embed.py` — протокол Embedder; `HashEmbedder` (zero-dep, по умолчанию);
      `SentenceTransformerEmbedder` (опционально, extra); фабрика по env
- [x] `bm25.py` — собственная реализация BM25 Okapi
- [x] `store.py` — хранилище чанков + векторов (numpy), персист в диск
- DoD: юнит-тесты на чанки/bm25/store проходят

### 2. Retrieval
- [x] `retrieval.py` — гибрид: dense + BM25 → RRF-фьюжн → опциональный rerank (LLM)
- DoD: тест: запрос «клапан 245645» поднимает нужный чанк в top-1

### 3. RAG-пайплайн с цитатами
- [x] `llm.py` — OpenAI-совместимый клиент (httpx) + `FakeLLM` для тестов
- [x] `rag.py` — question → retrieval → prompt с нумерованными сниппетами →
      ответ + список источников (doc, chunk, snippet, score)
- DoD: с FakeLLM ответ содержит цитаты [1]/[2] и sources непусты

### 4. API (FastAPI)
- [x] `app.py`: POST /ingest, POST /query, POST /eval, GET /traces, GET /health, GET / (дашборд)
- DoD: TestClient-тесты на все эндпоинты

### 5. Наблюдаемость
- [x] `observe.py` — sqlite-трейс каждого запроса (latency, токены, источники, скоры);
      дашборд HTML поверх /traces + /eval/latest
- DoD: после /query трейс появляется в /traces

### 6. Eval и CI-гейт
- [x] `tools/make_demo_docs.py` — демо-корпус (спецификация вентиляции) с известными фактами
- [x] `goldens/golden.json` — вопросы + ожидаемые источники + ключевые слова ответа
- [x] `evalset.py` — метрики: retrieval recall@k, answer keyword-hit,
      faithfulness через LLM-as-judge; отчёт JSON
- [x] `tools/eval_gate.py` — прогон с фейковым бэкендом, exit≠0 при регрессии
- DoD: гейт зелёный локально и в CI

### 7. Тесты
- [x] pytest: chunking, bm25, store, hybrid, rag, api, eval — всё на fake-бэкендах
- DoD: `pytest` зелёный, < 30 c

### 8. CI
- [x] `.github/workflows/ci.yml`: pytest + eval-gate на ubuntu
- DoD: бейдж зелёный

### 9. Docker
- [x] `Dockerfile` + `docker-compose.yml` (сервис + опциональный ollama)
- DoD: файлы в репо; на этой машине Docker нет → помечено «предоставлено, не проверялось»

### 10. Документация
- [x] README: что это, зачем (архитектура), quickstart, eval-отчёт, скриншоты дашборда,
      ограничения, связь с остальным портфолио
- DoD: README читается как продукт

### 11. Локальный e2e на живом Strata
- [x] Запустить сервер, проиндексировать демо-документы, задать вопросы,
      проверить цитаты и eval с реальной LLM
- DoD: живой ответ с цитатами + eval-отчёт сохранён

### 12. Публикация
- [x] Пуш на GitHub (репо `groundtruth`), бейджи в README
- DoD: репо публичный, CI зелёный
