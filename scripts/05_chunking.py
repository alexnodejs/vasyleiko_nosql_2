# scripts/05_chunking.py
# Запуск: .venv/bin/python scripts/05_chunking.py (з кореня проєкту)
# Частина 4 "Chunking": порівняння двох стратегій нарізання анотацій
# (фіксовані вікна слів з перекриттям vs семантичні чанки по реченнях),
# індексація чанків у два окремі індекси Pinecone та порівняльний пошук.

import os
import re
import time

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"
N_PAPERS = 30
CHUNK_WORDS = 80
OVERLAP_WORDS = 20
BATCH_SIZE = 100

TEST_QUERIES = [
    "deep learning for image recognition",
    "optimization of neural network training",
]


def fixed_size_chunks(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    # Перекриття потрібне, щоб думка, розрізана межею вікна, повністю
    # потрапила хоча б в один із сусідніх чанків.
    words = text.split()
    step = size - overlap
    chunks = []
    start = 0
    while start < len(words):
        window = words[start:start + size]
        # Куций хвіст (< ~10 слів) не несе самостійного змісту і лише
        # засмічує індекс — він і так покритий перекриттям попереднього вікна.
        if len(window) >= 10 or not chunks:
            chunks.append(" ".join(window))
        if start + size >= len(words):
            break
        start += step
    return chunks


def semantic_chunks(text, max_words=CHUNK_WORDS):
    # Речення — мінімальна смислова одиниця, тому межі чанків проходять
    # лише між реченнями: жодне речення не ріжеться посередині.
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current = []
    current_len = 0
    for sent in sentences:
        n_words = len(sent.split())
        # Жадібно накопичуємо, поки додавання наступного речення не
        # перевищить ліміт; надто довге одиночне речення стає окремим чанком,
        # бо різати його — втрачати сенс стратегії.
        if current and current_len + n_words > max_words:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sent)
        current_len += n_words
    if current:
        chunks.append(" ".join(current))
    return chunks


def recreate_index(pc, name):
    # Чанкові індекси малі, тож найпростіша гарантія ідемпотентності —
    # знести старий індекс і створити заново: статистика точно
    # відповідатиме поточному запуску, без "хвостів" від попередніх.
    if name in pc.list_indexes().names():
        print(f"Індекс '{name}' вже існує — видаляю для чистого перезапуску...")
        pc.delete_index(name)
        while name in pc.list_indexes().names():
            time.sleep(2)
    print(f"Створюю індекс '{name}'...")
    # Starter-тариф Pinecone дозволяє serverless лише в aws/us-east-1.
    pc.create_index(
        name=name,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(name).status["ready"]:
        time.sleep(2)
    print(f"Індекс '{name}' готовий.")
    return pc.Index(name)


def build_records(selected, chunks_by_paper, id_suffix):
    records = []
    for i, row in selected.iterrows():
        for n, chunk in enumerate(chunks_by_paper[i]):
            records.append({
                # i — позиційний індекс статті у повному df, як і в
                # головному індексі "arxiv-papers" (paper_<i>).
                "id": f"paper_{i}_{id_suffix}_{n}",
                "metadata": {
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "chunk_text": chunk,
                    "chunk_num": int(n),
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                },
            })
    return records


def upsert_records(index, records, embeddings, label):
    vectors = [
        {"id": rec["id"], "values": emb.tolist(), "metadata": rec["metadata"]}
        for rec, emb in zip(records, embeddings)
    ]
    for start in tqdm(range(0, len(vectors), BATCH_SIZE), desc=f"Upsert ({label})"):
        index.upsert(vectors=vectors[start:start + BATCH_SIZE])


def wait_for_count(index, expected, name):
    # Serverless-індекси Pinecone узгоджуються з затримкою (eventually
    # consistent), тому одразу після upsert лічильник може відставати —
    # опитуємо, поки він не досягне очікуваного значення.
    waited = 0
    while True:
        total = index.describe_index_stats().total_vector_count
        print(f"  {name}: {total}/{expected} векторів")
        if total >= expected:
            break
        if waited >= 120:
            print(f"  Увага: за {waited} с лічильник не досяг {expected} — "
                  "статистика може оновитися пізніше.")
            break
        time.sleep(5)
        waited += 5


def print_matches(res, label):
    print(f"  --- Індекс: {label} ---")
    for rank, match in enumerate(res["matches"], start=1):
        meta = match["metadata"]
        snippet = meta["chunk_text"][:150].replace("\n", " ")
        print(f"  {rank}. [{match['score']:.4f}] {meta['title']}")
        print(f"     чанк №{int(meta['chunk_num'])}: {snippet}...")


def main():
    load_dotenv()
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    print("=" * 70)
    print("=== Крок 1: відбір статей з найдовшими анотаціями ===")
    df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)
    word_counts = df["abstract"].str.split().str.len()
    # Найдовші анотації — саме той випадок, де chunking має сенс:
    # короткі тексти й так вміщуються в один чанк.
    selected_idx = word_counts.nlargest(N_PAPERS).index
    selected = df.loc[selected_idx]
    sel_counts = word_counts.loc[selected_idx]
    print(f"Відібрано {len(selected)} статей з найдовшими анотаціями.")
    print(f"Довжина анотацій (слів): мін={sel_counts.min()}, "
          f"макс={sel_counts.max()}, середня={sel_counts.mean():.1f}")

    print("=" * 70)
    print("=== Крок 2: нарізання анотацій двома стратегіями ===")
    fixed_by_paper = {i: fixed_size_chunks(row["abstract"])
                      for i, row in selected.iterrows()}
    sem_by_paper = {i: semantic_chunks(row["abstract"])
                    for i, row in selected.iterrows()}
    records_fixed = build_records(selected, fixed_by_paper, "fixed")
    records_sem = build_records(selected, sem_by_paper, "sem")
    print(f"Fixed-size: {len(records_fixed)} чанків, "
          f"semantic: {len(records_sem)} чанків.")

    print("=" * 70)
    print("=== Крок 3: обчислення ембедингів чанків ===")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Пристрій: {device}")
    # Попередження "No sentence-transformers model found... mean pooling" —
    # очікуване: у specter2_base немає конфігурації sentence-transformers,
    # тож бібліотека сама додає mean pooling.
    model = SentenceTransformer(MODEL_NAME, device=device)
    emb_fixed = model.encode(
        [rec["metadata"]["chunk_text"] for rec in records_fixed],
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    emb_sem = model.encode(
        [rec["metadata"]["chunk_text"] for rec in records_sem],
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    print("=" * 70)
    print("=== Крок 4: створення індексів та завантаження чанків ===")
    idx_fixed = recreate_index(pc, INDEX_FIXED)
    idx_sem = recreate_index(pc, INDEX_SEMANTIC)
    upsert_records(idx_fixed, records_fixed, emb_fixed, INDEX_FIXED)
    upsert_records(idx_sem, records_sem, emb_sem, INDEX_SEMANTIC)
    print("Очікую узгодження статистики індексів...")
    wait_for_count(idx_fixed, len(records_fixed), INDEX_FIXED)
    wait_for_count(idx_sem, len(records_sem), INDEX_SEMANTIC)

    print("=" * 70)
    print("=== Крок 5: статистика чанків за стратегіями ===")
    for label, records in [("fixed-size", records_fixed), ("semantic", records_sem)]:
        lens = [len(rec["metadata"]["chunk_text"].split()) for rec in records]
        print(f"{label}: всього чанків = {len(records)}, "
              f"середня довжина = {np.mean(lens):.1f} слів")

    # Ілюстрація для теоретичного питання: фіксовані вікна ріжуть речення
    # посередині — показуємо стик двох сусідніх чанків однієї статті.
    example = None
    for i in selected.index:
        chunks = fixed_by_paper[i]
        if len(chunks) >= 2 and not re.search(r"[.!?]$", chunks[0]):
            example = (i, chunks[0], chunks[1])
            break
    if example is not None:
        i, ch0, ch1 = example
        print(f"\nПриклад розрізаного речення (стаття paper_{i}, стратегія fixed):")
        print(f"  кінець чанка 0:   ...{' '.join(ch0.split()[-10:])}")
        print(f"  початок чанка 1:  {' '.join(ch1.split()[:10])}...")
        print("  Речення обірване на межі вікна — semantic-стратегія такого не допускає.")
    else:
        print("\nПрикладу розрізаного речення не знайдено: усі перші чанки "
              "випадково завершилися на межі речення.")

    print("=" * 70)
    print("=== Крок 6: порівняльний пошук по чанкових індексах ===")
    for query in TEST_QUERIES:
        q_emb = model.encode(query, normalize_embeddings=True).tolist()
        print(f"\nЗапит: '{query}'")
        for label, index in [(INDEX_FIXED, idx_fixed), (INDEX_SEMANTIC, idx_sem)]:
            res = index.query(vector=q_emb, top_k=5, include_metadata=True)
            print_matches(res, label)

    print("=" * 70)
    print("Частину 4 (chunking) завершено.")


if __name__ == "__main__":
    main()
