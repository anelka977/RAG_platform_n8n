# Kazakhstan Companies RAG

Локальный RAG-пайплайн для поиска по базе юридических лиц Казахстана.

## Что реализовано

- FastAPI-приложение с endpoint'ами `/health`, `/ingest`, `/search`, `/ask`
- Индексация CSV-файла в Qdrant
- Локальный retrieval по векторному индексу
- Резервный режим без внешних моделей: детерминированный ответ по найденным данным
- Поддержка локальной LLM через Ollama при наличии `OLLAMA_BASE_URL`
- `docker-compose.yml` для `app`, `qdrant`, `n8n`
- Экспорт `n8n` workflow в `n8n/workflows/company_rag_workflow.json`
- Отчёт по архитектурным решениям в `REPORT.md`

## Структура

- `app/main.py` — API и логика RAG
- `data/sample_companies.csv` — тестовый датасет
- `docker-compose.yml` — локальный запуск сервисов
- `n8n/workflows/company_rag_workflow.json` — workflow для ingest и query
- `REPORT.md` — письменный анализ по заданию

## Запуск

### Вариант 1. Локально через venv

```bash
./venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Вариант 2. Через Docker Compose

```bash
docker compose up --build
```

## Переменные окружения

- `QDRANT_HOST` — хост Qdrant, по умолчанию `qdrant`
- `QDRANT_PORT` — порт Qdrant, по умолчанию `6333`
- `DATA_PATH` — путь к CSV-файлу
- `OLLAMA_BASE_URL` — адрес локального Ollama, например `http://ollama:11434`
- `OLLAMA_MODEL` — имя модели, например `llama3.2:3b`

Если Qdrant недоступен, приложение автоматически переключается в in-memory режим. Это полезно для локальной проверки без поднятого контейнера.

## Использование API

### Проверка сервиса

```bash
curl http://localhost:8000/health
```

### Индексация данных

```bash
curl -X POST http://localhost:8000/ingest
```

### Поиск

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question":"Найди активные IT-компании в Алматы","top_k":5}'
```

### Ответ на вопрос

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Какой статус у компании ТОО \"Континент Тех\"?","top_k":3}'
```

## Что проверено

- `docker compose config`
- импорт `app.main`
- `POST /ingest`
- `POST /search`
- `POST /ask`

## Ограничения текущей версии

- Вместо полноценной embedding-модели используется локальное хеширующее векторное представление, чтобы проект запускался без скачивания моделей
- Если Ollama не подключён, ответ формируется детерминированно на основе найденных записей
- Для production-версии стоит заменить локальный embedding на `bge-m3`, `multilingual-e5` или аналогичную multilingual-модель
