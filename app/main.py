from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, PointStruct, VectorParams

app = FastAPI(title="Kazakhstan Companies RAG")

COLLECTION_NAME = "companies"
VECTOR_SIZE = 256

DATA_PATH = Path(os.getenv("DATA_PATH", "/data/sample_companies.csv"))
if not DATA_PATH.exists():
    DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_companies.csv"

QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

STATUS_SYNONYMS = {
    "актив": "Активно",
    "действ": "Активно",
    "работа": "Активно",
    "ликвид": "Ликвидировано",
    "закры": "Ликвидировано",
}

ACTIVITY_ALIASES = {
    "it": [
        "Разработка программного обеспечения",
        "Телекоммуникации",
        "Техническое обслуживание оборудования",
    ],
    "айти": [
        "Разработка программного обеспечения",
        "Телекоммуникации",
        "Техническое обслуживание оборудования",
    ],
    "программ": ["Разработка программного обеспечения"],
    "строит": ["Строительство зданий и сооружений"],
    "строитель": ["Строительство зданий и сооружений"],
    "логист": ["Транспорт и логистика"],
    "транспорт": ["Транспорт и логистика"],
    "финанс": ["Финансовые услуги"],
    "консалт": ["Консалтинговые услуги"],
    "реклам": ["Рекламные услуги"],
    "телеком": ["Телекоммуникации"],
    "образов": ["Образовательные услуги"],
    "ресто": ["Ресторанный бизнес"],
}

qdrant: QdrantClient | None = None
qdrant_mode = "uninitialized"


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(5, ge=1, le=20)


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.strip().lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w\-]+", normalize_text(text), flags=re.UNICODE)


def term_variants(term: str) -> set[str]:
    normalized = normalize_text(term)
    variants = {normalized}

    if len(normalized) > 4 and normalized[-1] in {"а", "ы", "я", "ь"}:
        variants.add(normalized[:-1])

    return {item for item in variants if len(item) >= 3}


def question_matches_term(question: str, term: str) -> bool:
    normalized_question = normalize_text(question)
    return any(variant in normalized_question for variant in term_variants(term))


def hash_index(token: str) -> int:
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % VECTOR_SIZE


def embed_text(text: str) -> list[float]:
    vector = np.zeros(VECTOR_SIZE, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vector.tolist()

    for token in tokens:
        vector[hash_index(f"tok:{token}")] += 1.0
        if len(token) > 2:
            for index in range(len(token) - 2):
                gram = token[index : index + 3]
                vector[hash_index(f"tri:{gram}")] += 0.35

    norm = np.linalg.norm(vector)
    if norm:
        vector = vector / norm
    return vector.tolist()


def build_company_text(row: pd.Series) -> str:
    return (
        f"БИН {row['БИН']}. Компания {row['Название']}. "
        f"Город {row['Город']}. Вид деятельности {row['Вид деятельности']}. "
        f"Статус {row['Статус']}. Дата регистрации {row['Дата регистрации']}."
    )


def read_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    dataframe = pd.read_csv(DATA_PATH)
    dataframe = dataframe.fillna("")
    return dataframe


def collect_metadata(dataframe: pd.DataFrame) -> dict[str, list[str]]:
    return {
        "cities": sorted(dataframe["Город"].dropna().astype(str).unique().tolist()),
        "activities": sorted(
            dataframe["Вид деятельности"].dropna().astype(str).unique().tolist()
        ),
        "statuses": sorted(dataframe["Статус"].dropna().astype(str).unique().tolist()),
        "names": sorted(dataframe["Название"].dropna().astype(str).unique().tolist()),
    }


def connect_qdrant() -> tuple[QdrantClient, str]:
    try:
        client = QdrantClient(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
            timeout=3,
            check_compatibility=False,
        )
        client.get_collections()
        return client, f"remote:{QDRANT_HOST}:{QDRANT_PORT}"
    except Exception:
        client = QdrantClient(":memory:")
        return client, "memory"


def ensure_qdrant() -> QdrantClient:
    global qdrant, qdrant_mode
    if qdrant is None:
        qdrant, qdrant_mode = connect_qdrant()
    return qdrant


def collection_exists(client: QdrantClient, collection_name: str) -> bool:
    try:
        collections = client.get_collections().collections
        return any(item.name == collection_name for item in collections)
    except Exception:
        return False


def ensure_collection(client: QdrantClient) -> None:
    if collection_exists(client, COLLECTION_NAME):
        return
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )


def ingest_dataset() -> dict[str, Any]:
    client = ensure_qdrant()
    dataframe = read_dataset()

    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    points: list[PointStruct] = []
    for index, row in dataframe.iterrows():
        payload = {
            "bin": str(row["БИН"]),
            "name": str(row["Название"]),
            "city": str(row["Город"]),
            "activity": str(row["Вид деятельности"]),
            "status": str(row["Статус"]),
            "registration_date": str(row["Дата регистрации"]),
            "content": build_company_text(row),
        }
        points.append(
            PointStruct(
                id=index + 1,
                vector=embed_text(payload["content"]),
                payload=payload,
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    return {
        "status": "indexed",
        "records": len(points),
        "collection": COLLECTION_NAME,
        "vector_size": VECTOR_SIZE,
        "qdrant_mode": qdrant_mode,
    }


def ensure_index_ready() -> None:
    client = ensure_qdrant()
    if not collection_exists(client, COLLECTION_NAME):
        ingest_dataset()


def detect_filters(question: str, dataframe: pd.DataFrame) -> dict[str, Any]:
    normalized_question = normalize_text(question)
    metadata = collect_metadata(dataframe)

    filters: dict[str, Any] = {"cities": [], "statuses": [], "activities": [], "company_names": []}

    for city in metadata["cities"]:
        if question_matches_term(normalized_question, city):
            filters["cities"].append(city)

    for status in metadata["statuses"]:
        if question_matches_term(normalized_question, status):
            filters["statuses"].append(status)

    for key, status in STATUS_SYNONYMS.items():
        if key in normalized_question and status not in filters["statuses"]:
            filters["statuses"].append(status)

    for activity in metadata["activities"]:
        if question_matches_term(normalized_question, activity):
            filters["activities"].append(activity)

    for alias, mapped in ACTIVITY_ALIASES.items():
        if alias in normalized_question:
            for activity in mapped:
                if activity not in filters["activities"]:
                    filters["activities"].append(activity)

    for company_name in metadata["names"]:
        normalized_name = normalize_text(company_name)
        if normalized_name and normalized_name in normalized_question:
            filters["company_names"].append(company_name)

    return filters


def payload_matches_filters(payload: dict[str, Any], filters: dict[str, Any]) -> bool:
    if filters["company_names"] and payload["name"] not in filters["company_names"]:
        return False
    if filters["cities"] and payload["city"] not in filters["cities"]:
        return False
    if filters["statuses"] and payload["status"] not in filters["statuses"]:
        return False
    if filters["activities"] and payload["activity"] not in filters["activities"]:
        return False
    return True


def rerank_score(payload: dict[str, Any], base_score: float, filters: dict[str, Any], question: str) -> float:
    score = float(base_score)
    normalized_question = normalize_text(question)

    if filters["company_names"] and payload["name"] in filters["company_names"]:
        score += 1.0
    if filters["cities"] and payload["city"] in filters["cities"]:
        score += 0.35
    if filters["statuses"] and payload["status"] in filters["statuses"]:
        score += 0.35
    if filters["activities"] and payload["activity"] in filters["activities"]:
        score += 0.45
    if payload["bin"] in normalized_question:
        score += 1.0

    return score


def search_records(question: str, top_k: int) -> list[dict[str, Any]]:
    ensure_index_ready()
    client = ensure_qdrant()
    dataframe = read_dataset()
    filters = detect_filters(question, dataframe)

    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=embed_text(question),
            limit=max(20, top_k * 5),
            with_payload=True,
        )
    except UnexpectedResponse as exc:
        raise HTTPException(status_code=500, detail=f"Qdrant query failed: {exc}") from exc

    ranked_results: list[dict[str, Any]] = []
    for point in response.points:
        payload = dict(point.payload or {})
        if not payload_matches_filters(payload, filters):
            continue

        ranked_results.append(
            {
                "score": rerank_score(payload, point.score or 0.0, filters, question),
                "bin": payload["bin"],
                "name": payload["name"],
                "city": payload["city"],
                "activity": payload["activity"],
                "status": payload["status"],
                "registration_date": payload["registration_date"],
                "content": payload["content"],
            }
        )

    if not ranked_results and any(filters.values()):
        dataframe_filtered = dataframe.copy()
        if filters["company_names"]:
            dataframe_filtered = dataframe_filtered[
                dataframe_filtered["Название"].isin(filters["company_names"])
            ]
        if filters["cities"]:
            dataframe_filtered = dataframe_filtered[dataframe_filtered["Город"].isin(filters["cities"])]
        if filters["statuses"]:
            dataframe_filtered = dataframe_filtered[
                dataframe_filtered["Статус"].isin(filters["statuses"])
            ]
        if filters["activities"]:
            dataframe_filtered = dataframe_filtered[
                dataframe_filtered["Вид деятельности"].isin(filters["activities"])
            ]

        for _, row in dataframe_filtered.head(top_k).iterrows():
            ranked_results.append(
                {
                    "score": 1.0,
                    "bin": str(row["БИН"]),
                    "name": str(row["Название"]),
                    "city": str(row["Город"]),
                    "activity": str(row["Вид деятельности"]),
                    "status": str(row["Статус"]),
                    "registration_date": str(row["Дата регистрации"]),
                    "content": build_company_text(row),
                }
            )

    ranked_results.sort(key=lambda item: item["score"], reverse=True)
    return ranked_results[:top_k]


def build_context(results: list[dict[str, Any]]) -> str:
    return "\n".join(
        [
            (
                f"{index}. {item['name']} | БИН: {item['bin']} | Город: {item['city']} | "
                f"Вид деятельности: {item['activity']} | Статус: {item['status']} | "
                f"Дата регистрации: {item['registration_date']}"
            )
            for index, item in enumerate(results, start=1)
        ]
    )


def ask_ollama(question: str, results: list[dict[str, Any]]) -> str | None:
    if not OLLAMA_BASE_URL:
        return None

    prompt = (
        "Ты отвечаешь только по найденным записям компаний Казахстана. "
        "Не придумывай факты и не добавляй данные вне контекста. "
        "Если информации недостаточно, так и скажи.\n\n"
        f"Вопрос: {question}\n\n"
        f"Контекст:\n{build_context(results)}\n\n"
        "Ответь кратко на русском языке."
    )

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        answer = str(data.get("response", "")).strip()
        return answer or None
    except Exception:
        return None


def build_fallback_answer(question: str, results: list[dict[str, Any]]) -> str:
    normalized_question = normalize_text(question)
    if not results:
        return "По базе компаний релевантных записей не найдено."

    if ("статус" in normalized_question or "какой статус" in normalized_question) and len(results) == 1:
        item = results[0]
        return f"Статус компании {item['name']} — {item['status']}."

    if "сколько" in normalized_question:
        return f"Найдено {len(results)} релевантных компаний."

    if len(results) == 1:
        item = results[0]
        return (
            f"Найдена компания {item['name']} (БИН {item['bin']}) в городе {item['city']}. "
            f"Вид деятельности: {item['activity']}. Статус: {item['status']}. "
            f"Дата регистрации: {item['registration_date']}."
        )

    preview = "; ".join(
        [f"{item['name']} ({item['city']}, {item['activity']}, {item['status']})" for item in results[:3]]
    )
    return f"Найдено {len(results)} релевантных компаний. Примеры: {preview}."


@app.on_event("startup")
def startup() -> None:
    ensure_qdrant()


@app.get("/")
def root() -> dict[str, Any]:
    ensure_qdrant()
    return {
        "status": "ok",
        "service": "Kazakhstan Companies RAG",
        "collection": COLLECTION_NAME,
        "qdrant_mode": qdrant_mode,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    ensure_qdrant()
    return {
        "status": "ok",
        "qdrant_mode": qdrant_mode,
        "dataset_path": str(DATA_PATH),
        "ollama_enabled": bool(OLLAMA_BASE_URL),
    }


@app.post("/ingest")
def ingest() -> dict[str, Any]:
    try:
        return ingest_dataset()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    results = search_records(request.question, request.top_k)
    return {
        "question": request.question,
        "top_k": request.top_k,
        "results": results,
        "count": len(results),
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    results = search_records(request.question, request.top_k)
    ollama_answer = ask_ollama(request.question, results)
    answer = ollama_answer or build_fallback_answer(request.question, results)
    return {
        "question": request.question,
        "answer": answer,
        "matches": results,
        "generator_mode": "ollama" if ollama_answer else "fallback",
    }
