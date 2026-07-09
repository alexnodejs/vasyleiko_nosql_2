# scripts/06_hybrid_search.py
# Запуск: .venv/bin/python scripts/06_hybrid_search.py (з кореня проєкту)
#
# Частина 5. Гібридний пошук: локальний BM25 (лексичний) + Pinecone
# (векторний, індекс "arxiv-papers"), об'єднання результатів через
# Reciprocal Rank Fusion (RRF). Наприкінці — порівняння впливу
# параметра k у формулі RRF (для теорпитання 3).

import os
import re

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K      = 10  # беремо ширше, щоб RRF міг переранжувати
RRF_K      = 60

# Три запити з методички: кожен показує сильні сторони різних методів —
# точний термін виграє у BM25, ім'я автора — лексичне збігання,
# перефразування без термінів — семантичний (векторний) пошук
QUERIES = [
    ("BERT fine-tuning", "точний термін"),
    ("Yann LeCun convolutional networks", "ім'я автора"),
    ("making computers understand human emotions from text",
     "перефразування без явних термінів"),
]

load_dotenv()

df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

print("=" * 70)
print("=== Підготовка: модель, Pinecone, BM25 ===")

# На Apple Silicon кодування запиту на MPS швидше, ніж на CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Пристрій для моделі: {device}")

# specter2_base не має конфігурації sentence-transformers, тому бібліотека
# сама додає mean pooling і друкує попередження "No sentence-transformers
# model found..." — це очікувана поведінка, не помилка
model = SentenceTransformer(MODEL_NAME, device=device)

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
print(f"Підключено до індексу Pinecone: {INDEX_NAME}")

# rank_bm25 не робить жодної попередньої обробки тексту,
# тому токенізація і нижній регістр — повністю на нашому боці
def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# BM25 індексуємо по тих самих полях, що й вектори (title + abstract),
# щоб порівняння методів було чесним
corpus = (df["title"] + " " + df["abstract"]).tolist()
tokenized_corpus = [tokenize(doc) for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)
print(f"BM25-індекс побудовано, документів: {len(tokenized_corpus)}")


def bm25_search(query: str, k: int = TOP_K) -> list[tuple[int, float]]:
    """Лексичний пошук: (позиційний індекс у df, BM25-оцінка), за спаданням."""
    scores = bm25.get_scores(tokenize(query))
    top_idx = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_idx]


def vector_search(query: str, k: int = TOP_K) -> list[tuple[int, float]]:
    """Семантичний пошук через Pinecone: (позиційний індекс у df, cosine)."""
    # Нормалізація обов'язкова: індекс будувався на L2-нормалізованих векторах
    query_vec = model.encode(query, normalize_embeddings=True)
    res = index.query(vector=query_vec.tolist(), top_k=k, include_metadata=False)
    # id вектора має формат "paper_<i>", де i — позиційний індекс рядка parquet
    return [(int(m["id"].split("_")[1]), float(m["score"])) for m in res["matches"]]


def rrf_fusion(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """
    Reciprocal Rank Fusion: score(d) = сума по списках 1 / (k + rank),
    rank починається з 1. RRF працює лише з позиціями, тому непорівнянні
    шкали BM25 і cosine не заважають об'єднанню.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search(query: str, rrf_k: int = RRF_K):
    """Гібрид: RRF поверх топ-10 BM25 і топ-10 векторного пошуку."""
    bm25_results = bm25_search(query, k=TOP_K)
    vector_results = vector_search(query, k=TOP_K)
    fused = rrf_fusion(
        [[i for i, _ in bm25_results], [i for i, _ in vector_results]],
        k=rrf_k,
    )
    return fused, bm25_results, vector_results


def short(title: str, width: int = 70) -> str:
    """Обрізаємо довгі заголовки, щоб вивід залишався читабельним."""
    return title if len(title) <= width else title[: width - 3] + "..."


# Кешуємо сирі результати, щоб у блоці про вплив k не звертатися
# до Pinecone і моделі повторно
cached: dict[str, tuple[list, list]] = {}

for query, note in QUERIES:
    print("=" * 70)
    print(f'=== Запит: "{query}" ({note}) ===')

    fused, bm25_results, vector_results = hybrid_search(query)
    cached[query] = (bm25_results, vector_results)

    print("\n--- Топ-5 BM25 (лексичний) ---")
    for rank, (i, score) in enumerate(bm25_results[:5], start=1):
        row = df.iloc[i]
        print(f"{rank}. [BM25 {score:7.3f}] {short(row['title'])} "
              f"({row['year']}, {row['category']})")

    print("\n--- Топ-5 векторний (Pinecone, cosine) ---")
    for rank, (i, score) in enumerate(vector_results[:5], start=1):
        row = df.iloc[i]
        print(f"{rank}. [cos {score:.4f}] {short(row['title'])} "
              f"({row['year']}, {row['category']})")

    print("\n--- Топ-5 гібридний (RRF) ---")
    bm25_ids = {i for i, _ in bm25_results}
    vector_ids = {i for i, _ in vector_results}
    ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    for rank, (i, score) in enumerate(ranked[:5], start=1):
        row = df.iloc[i]
        # Позначаємо, з якого методу документ потрапив у гібридний топ —
        # видно, що RRF винагороджує присутність в обох списках
        if i in bm25_ids and i in vector_ids:
            source = "обидва"
        elif i in bm25_ids:
            source = "BM25"
        else:
            source = "вектор"
        print(f"{rank}. [RRF {score:.5f}] [{source:>6}] {short(row['title'])}")

print("=" * 70)
print("=== Вплив параметра k у RRF ===")

# Малий k різко підсилює верхівку кожного списку: при k=1 перший ранг дає
# 1/2, другий — 1/3 (розрив 50%), тож перемагають одноосібні лідери.
# Великий k (типово 60) згладжує різницю рангів: 1/61 проти 1/62, тому
# нагору виходять документи-консенсус з обох списків. Це основа
# відповіді на теорпитання 3.
first_query = QUERIES[0][0]
bm25_results, vector_results = cached[first_query]
rankings = [[i for i, _ in bm25_results], [i for i, _ in vector_results]]

top_k60 = sorted(rrf_fusion(rankings, k=60).items(),
                 key=lambda x: x[1], reverse=True)[:5]
top_k1 = sorted(rrf_fusion(rankings, k=1).items(),
                key=lambda x: x[1], reverse=True)[:5]

print(f'\nЗапит: "{first_query}", топ-5 RRF поруч:\n')
print(f"{'k=60':<57} | k=1")
print("-" * 115)
for (i60, _), (i1, _) in zip(top_k60, top_k1):
    left = short(df.iloc[i60]["title"], 55)
    right = short(df.iloc[i1]["title"], 55)
    print(f"{left:<57} | {right}")

ids60 = [i for i, _ in top_k60]
ids1 = [i for i, _ in top_k1]
common = len(set(ids60) & set(ids1))
diff_positions = sum(1 for a, b in zip(ids60, ids1) if a != b)
print(f"\nСпільних документів у топ-5: {common} із 5")
print(f"Позицій з різними документами: {diff_positions} із 5")
print("Порядок збігається повністю: "
      + ("так" if ids60 == ids1 else "ні"))

print("=" * 70)
print("Гібридний пошук завершено.")
