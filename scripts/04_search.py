# scripts/04_search.py
# Запуск: .venv/bin/python scripts/04_search.py (з кореня проєкту)
#
# Частина 3. Пошукові запити:
#   - чистий семантичний пошук по індексу Pinecone;
#   - пошук з фільтрацією за метаданими (category, year) та порівняння видач;
#   - локальне порівняння метрик схожості (cosine, dot product, L2)
#     на повному масиві embeddings/embeddings.npy.
#
# Скрипт лише читає дані та індекс, нічого не змінює — безпечний для перезапуску.

import os

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

INDEX_NAME      = "arxiv-papers"
MODEL_NAME      = "allenai/specter2_base"
TOP_K           = 5
DATA_FILE       = "data/arxiv_subset.parquet"
EMBEDDINGS_FILE = "embeddings/embeddings.npy"

load_dotenv()

# ---------------------------------------------------------------------------
# Крок 1. Підключення до індексу та завантаження моделі
# ---------------------------------------------------------------------------
print("=" * 70)
print("=== Підключення до Pinecone та завантаження моделі ===")

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

# MPS (Apple Silicon) помітно прискорює кодування запитів; fallback на CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Пристрій для моделі: {device}")

# SPECTER2 не має конфігурації sentence-transformers, тому бібліотека
# автоматично додає mean pooling і друкує попередження — це очікувано
model = SentenceTransformer(MODEL_NAME, device=device)

# Parquet потрібен, щоб діставати ПОВНИЙ abstract: у метаданих Pinecone
# він обрізаний через ліміт на розмір метаданих
df = pd.read_parquet(DATA_FILE).reset_index(drop=True)  # для отримання повного abstract
print(f"Завантажено {len(df)} статей з {DATA_FILE}")


def encode_query(text: str) -> list[float]:
    """
    Кодуємо запит тією ж моделлю, що й статті, з нормалізацією —
    інакше cosine-скори в індексі будуть непорівнянними з навчальним корпусом.
    """
    return model.encode(text, normalize_embeddings=True).tolist()


def row_index_from_id(vector_id: str) -> int:
    """Вектори в індексі мають id виду "paper_<i>", де i — позиційний індекс у parquet."""
    return int(vector_id.split("_")[1])


def print_matches(matches: list, with_abstract: bool = False) -> None:
    """Єдиний формат виводу для всіх запитів, щоб видачі було легко порівнювати очима."""
    if not matches:
        print("  (немає результатів)")
        return
    for rank, match in enumerate(matches, start=1):
        meta = match["metadata"]
        print(f"  {rank}. [score={match['score']:.4f}] {meta['title']}")
        print(f"     категорія: {meta['category']}, рік: {int(meta['year'])}, id: {match['id']}")
        if with_abstract:
            # Повний abstract беремо з parquet за позиційним індексом
            abstract = df.loc[row_index_from_id(match["id"]), "abstract"]
            print(f"     анотація: {abstract[:200]}...")


# ---------------------------------------------------------------------------
# Крок 2. Чистий семантичний пошук
# ---------------------------------------------------------------------------
print("=" * 70)
print("=== Чистий семантичний пошук ===")

# Запит навмисно сформульований побутовою мовою, без термінів на кшталт
# "image classification" — щоб продемонструвати, що векторний пошук
# знаходить релевантні статті за змістом, а не за збігом ключових слів
SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"
print(f"Запит: '{SEMANTIC_QUERY}'\n")

semantic_vector = encode_query(SEMANTIC_QUERY)
semantic_res = index.query(vector=semantic_vector, top_k=TOP_K, include_metadata=True)
print_matches(semantic_res["matches"], with_abstract=True)

# ---------------------------------------------------------------------------
# Крок 3. Пошук з фільтрацією за метаданими
# ---------------------------------------------------------------------------
print("=" * 70)
print("=== Пошук з фільтрацією ===")

FILTER_QUERY = "reinforcement learning"
filter_vector = encode_query(FILTER_QUERY)

# Приклад A: свіжі статті конкретної категорії — типовий сценарій
# "що нового у моїй галузі за останні роки" (останні 5 років станом на 2026)
print(f"\nЗапит: '{FILTER_QUERY}'")
print("Приклад A: category = cs.LG, year >= 2022")
res_a = index.query(
    vector=filter_vector,
    top_k=TOP_K,
    include_metadata=True,
    filter={"category": {"$eq": "cs.LG"}, "year": {"$gte": 2022}},
)
print_matches(res_a["matches"])

# Приклад B: протилежний зріз — ранні роботи будь-якої категорії,
# щоб побачити, наскільки фільтр за часом змінює видачу того ж запиту
print("\nПриклад B: year < 2015 (будь-яка категорія)")
res_b = index.query(
    vector=filter_vector,
    top_k=TOP_K,
    include_metadata=True,
    filter={"year": {"$lt": 2015}},
)
print_matches(res_b["matches"])

# Нефільтрована видача того ж запиту — базова лінія для порівняння
print("\nБез фільтра (базова лінія для порівняння):")
res_plain = index.query(vector=filter_vector, top_k=TOP_K, include_metadata=True)
print_matches(res_plain["matches"])

ids_a     = {m["id"] for m in res_a["matches"]}
ids_b     = {m["id"] for m in res_b["matches"]}
ids_plain = {m["id"] for m in res_plain["matches"]}

print("\nПорівняння видач (перетин id у топ-5):")
print(f"  A (cs.LG, >=2022)  та без фільтра: {len(ids_a & ids_plain)} спільних")
print(f"  B (<2015)          та без фільтра: {len(ids_b & ids_plain)} спільних")
print(f"  A                  та B:           {len(ids_a & ids_b)} спільних")
print(
    "Висновок: фільтр за роком повністю або майже повністю змінює видачу — "
    "семантично найближчі статті розкидані за роками, тому часовий зріз "
    "витісняє їх іншими, менш близькими, але релевантними умовам фільтра."
)

# ---------------------------------------------------------------------------
# Крок 4. Порівняння метрик схожості локально
# ---------------------------------------------------------------------------
print("=" * 70)
print("=== Порівняння метрик схожості локально ===")

# Рахуємо на локальному масиві, а не в Pinecone: індекс підтримує лише одну
# метрику (cosine), а тут можна порівняти всі три на ідентичних даних
X = np.load(EMBEDDINGS_FILE)
q = np.array(encode_query(SEMANTIC_QUERY), dtype=np.float32)
print(f"Запит: '{SEMANTIC_QUERY}'")
print(f"Локальні ембедінги: {X.shape}")

# Вектори L2-нормовані, тому cosine та dot product математично збігаються,
# а L2-відстань монотонно пов'язана з ними: ||x-q||^2 = 2 - 2*cos(x,q)
cosine_scores = X @ q
dot_scores    = X @ q
l2_distances  = np.linalg.norm(X - q, axis=1)

top_cosine = np.argsort(cosine_scores)[::-1][:TOP_K]
top_dot    = np.argsort(dot_scores)[::-1][:TOP_K]
top_l2     = np.argsort(l2_distances)[:TOP_K]  # для відстані менше = краще

print("\nТоп-5 за cosine similarity (більше = краще):")
for rank, i in enumerate(top_cosine, start=1):
    print(f"  {rank}. [cos={cosine_scores[i]:.4f}] {df.loc[i, 'title']}")

print("\nТоп-5 за dot product (більше = краще):")
for rank, i in enumerate(top_dot, start=1):
    print(f"  {rank}. [dot={dot_scores[i]:.4f}] {df.loc[i, 'title']}")

print("\nТоп-5 за L2-відстанню (менше = краще):")
for rank, i in enumerate(top_l2, start=1):
    print(f"  {rank}. [L2={l2_distances[i]:.4f}] {df.loc[i, 'title']}")

print("\nПорівняння трьох топ-5 (id вектора за рангом):")
print(f"  {'ранг':<6}{'cosine':<14}{'dot':<14}{'L2':<14}")
for rank in range(TOP_K):
    print(
        f"  {rank + 1:<6}"
        f"{'paper_' + str(top_cosine[rank]):<14}"
        f"{'paper_' + str(top_dot[rank]):<14}"
        f"{'paper_' + str(top_l2[rank]):<14}"
    )

same_cos_dot = list(top_cosine) == list(top_dot)
same_cos_l2  = list(top_cosine) == list(top_l2)
print(f"\nCosine та dot дають ідентичний топ-5 (з порядком): {same_cos_dot}")
print(f"L2 дає той самий порядок, що й cosine: {same_cos_l2}")
print(
    "Висновок: для L2-нормованих векторів усі три метрики еквівалентні за "
    "ранжуванням — dot product дорівнює cosine, а L2-відстань монотонно "
    "спадає зі зростанням cosine, тому вибір метрики впливає лише на "
    "інтерпретацію числових значень, а не на порядок результатів."
)

print("=" * 70)
print("Частину 3 завершено.")
