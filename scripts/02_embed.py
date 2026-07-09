# scripts/02_embed.py
# Запуск: .venv/bin/python scripts/02_embed.py (з кореня проєкту)
# Частина 1.3 "Отримання ембеддингів": будуємо ембеддинги для 10 000 статей
# arXiv моделлю allenai/specter2_base і зберігаємо їх у embeddings/embeddings.npy.

import os
import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_EMB = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def main() -> None:
    print("=" * 70)
    print("=== Завантаження даних ===")
    df = pd.read_parquet(INPUT_PARQUET)
    # Скидаємо індекс, щоб позиційний номер рядка i збігався з рядком i
    # у embeddings.npy та з id "paper_<i>" у Pinecone.
    df = df.reset_index(drop=True)
    print(f"Завантажено записів: {len(df)}")

    print("=" * 70)
    print("=== Підготовка текстів ===")
    # SPECTER2 навчений саме на парах "назва [SEP] анотація", тому такий
    # формат входу дає найкращі наукові ембеддинги.
    texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()
    print(f"Підготовлено текстів: {len(texts)}")

    print("=" * 70)
    print("=== Завантаження моделі ===")
    # На Apple Silicon MPS прискорює кодування в рази порівняно з CPU.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Пристрій: {device}")
    # У specter2_base немає конфігурації sentence-transformers, тому бібліотека
    # сама обгортає модель mean pooling і друкує попередження
    # "No sentence-transformers model found..." — це очікувана поведінка.
    model = SentenceTransformer(MODEL_NAME, device=device)

    print("=" * 70)
    print("=== Кодування ===")
    start = time.time()
    # normalize_embeddings=True дає одиничні L2-норми, щоб cosine-метрика
    # в Pinecone працювала коректно.
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    elapsed = time.time() - start
    print(f"Час кодування: {elapsed:.1f} с ({elapsed / 60:.1f} хв)")

    print("=" * 70)
    print("=== Перевірка результату ===")
    embeddings = embeddings.astype(np.float32)
    print(f"Оброблено текстів: {embeddings.shape[0]}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    # Норма ~1.0 підтверджує, що нормалізація спрацювала і cosine в Pinecone
    # даватиме коректні оцінки схожості.
    print(f"L2-норма першого ембеддинга: {np.linalg.norm(embeddings[0]):.6f}")

    print("=" * 70)
    print("=== Збереження ===")
    os.makedirs(os.path.dirname(OUTPUT_EMB), exist_ok=True)
    np.save(OUTPUT_EMB, embeddings)
    print(f"Збережено у {OUTPUT_EMB}")


if __name__ == "__main__":
    main()
