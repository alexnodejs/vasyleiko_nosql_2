# scripts/03_load_to_pinecone.py
# Запуск: .venv/bin/python scripts/03_load_to_pinecone.py (з кореня проєкту)
# Частина 2 "Завантаження даних і метадані": створення індексу Pinecone,
# батчеве завантаження ембеддингів разом із метаданими та перевірка
# кількості векторів після завантаження.

import os
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200  # Pinecone рекомендує батчі до 200 векторів

# Обмеження на метадані: Pinecone дозволяє до 40KB на вектор, тому довгі
# текстові поля обрізаємо. Повний abstract лишається в parquet і
# підтягується за ID після пошуку.
ABSTRACT_MAX_CHARS = 500
AUTHORS_MAX_CHARS = 200

# Serverless очікує готовності індексу та консистентності статистики не
# миттєво, тому опитуємо з паузами замість одноразової перевірки.
READY_POLL_SEC = 2
STATS_POLL_SEC = 5
STATS_TIMEOUT_SEC = 120


def build_metadata(row):
    """Формує метадані для одного запису.

    Pinecone не приймає None у метаданих — такі ключі пропускаємо, а не
    записуємо порожні значення. Типи приводимо явно, бо parquet може
    віддавати numpy-типи, які клієнт Pinecone не серіалізує.
    """
    raw = {
        "arxiv_id": row["id"],
        "title": row["title"],
        "abstract": row["abstract"],
        "authors": row["authors"],
        "category": row["category"],
    }
    metadata = {}
    for key, value in raw.items():
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        text = str(value)
        if key == "abstract":
            text = text[:ABSTRACT_MAX_CHARS]
        elif key == "authors":
            text = text[:AUTHORS_MAX_CHARS]
        metadata[key] = text
    if row["year"] is not None and not pd.isna(row["year"]):
        # Pinecone вимагає нативний int, numpy.int64 не серіалізується.
        metadata["year"] = int(row["year"])
    return metadata


def main():
    load_dotenv()

    print("=" * 70)
    print("=== Підключення до Pinecone та створення індексу ===")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    # Ідемпотентність: повторний запуск не має падати через існуючий індекс.
    existing = pc.list_indexes().names()
    if INDEX_NAME in existing:
        print(f"Індекс '{INDEX_NAME}' вже існує, пропускаємо створення")
    else:
        print(f"Створюємо індекс '{INDEX_NAME}' (dim={VECTOR_DIM}, metric=cosine)")
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric="cosine",
            # Starter tier дозволяє лише aws/us-east-1.
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    # Індекс стає доступним не одразу після create_index, чекаємо готовності.
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        print("Індекс ще не готовий, чекаємо...")
        time.sleep(READY_POLL_SEC)
    index = pc.Index(INDEX_NAME)
    print(f"Індекс '{INDEX_NAME}' готовий до роботи")

    print("=" * 70)
    print("=== Завантаження даних та ембеддингів ===")
    # reset_index гарантує, що позиційний індекс i збігається з рядком
    # ембеддингів i та з ID вектора "paper_<i>" у Pinecone.
    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    emb = np.load(INPUT_EMBEDDINGS)
    print(f"Записів у parquet: {len(df)}, ембеддингів: {emb.shape}")

    # Розсинхрон між parquet та ембеддингами зіпсує відповідність ID -> текст,
    # тому падаємо одразу, а не завантажуємо некоректні дані.
    if len(df) != len(emb):
        raise ValueError(
            f"Кількість записів не збігається: parquet={len(df)}, embeddings={len(emb)}"
        )
    if emb.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"Розмірність ембеддингів {emb.shape[1]} не збігається з очікуваною {VECTOR_DIM}"
        )

    print("=" * 70)
    print("=== Формування векторів з метаданими ===")
    vectors = []
    for i, row in df.iterrows():
        vectors.append(
            {
                "id": f"paper_{i}",
                "values": emb[i].tolist(),
                "metadata": build_metadata(row),
            }
        )
    print(f"Підготовлено векторів: {len(vectors)}")

    print("=" * 70)
    print("=== Завантаження у Pinecone батчами ===")
    # Upsert ідемпотентний: повторний запуск перезаписує ті самі ID без дублів.
    for start in tqdm(range(0, len(vectors), BATCH_SIZE), desc="Upsert"):
        index.upsert(vectors=vectors[start : start + BATCH_SIZE])

    print("=" * 70)
    print("=== Перевірка кількості векторів в індексі ===")
    # Serverless-індекс eventually consistent: статистика оновлюється із
    # затримкою, тому опитуємо до досягнення очікуваної кількості.
    expected = len(df)
    deadline = time.time() + STATS_TIMEOUT_SEC
    total = index.describe_index_stats().total_vector_count
    while total < expected and time.time() < deadline:
        print(f"У статистиці {total} з {expected} векторів, чекаємо {STATS_POLL_SEC}с...")
        time.sleep(STATS_POLL_SEC)
        total = index.describe_index_stats().total_vector_count
    if total < expected:
        print(
            f"Увага: за {STATS_TIMEOUT_SEC}с статистика показує лише {total} "
            f"з {expected} векторів (можлива затримка консистентності)"
        )
    print(f"Всього векторів в індексі '{INDEX_NAME}': {total}")


if __name__ == "__main__":
    main()
