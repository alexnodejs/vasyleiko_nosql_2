# scripts/01_prepare_data.py
# Запуск: .venv/bin/python scripts/01_prepare_data.py (з кореня проєкту)
#
# Частина 1.1. Підготовка датасету arXiv: JSONL-снапшот -> data/arxiv_subset.parquet
#
# --- ЗМІНА ВІДНОСНО МЕТОДИЧКИ (пояснення у README, розділ "Частина 1") ---
# Оригінальний скрипт бере ПЕРШІ 10 000 рядків файлу. Але снапшот arXiv
# відсортований за id за зростанням, тому перші 10 000 записів — це статті
# виключно квітня-травня 2007 року (майже вся фізика: hep-ph, astro-ph...).
# На такій вибірці завдання з частин 3-6 вироджуються: фільтр
# "cs.LG за останні 5 років" повертає 0 результатів, а демо-запити на кшталт
# "BERT fine-tuning" не мають жодної релевантної статті (BERT з'явився 2018-го).
# Тому проходимо ВЕСЬ файл і випадково відбираємо 10 000 статей категорій cs.*
# (reservoir sampling, фіксований seed=42 для відтворюваності) — отримуємо
# вибірку з комп'ютерних наук за всі роки 2007-2025+.

import json
import os
import random

import pandas as pd
from tqdm import tqdm

INPUT_FILE  = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
SEED        = 42

os.makedirs("data", exist_ok=True)


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    # Запасний варіант: сирий рядок авторів
    return paper.get("authors", "").replace("\n", " ")


# Reservoir sampling: тримаємо в пам'яті рівно MAX_RECORDS записів,
# кожен cs.*-запис має рівну ймовірність потрапити у фінальну вибірку.
reservoir: list[dict] = []
seen_cs = 0
rng = random.Random(SEED)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Читаємо датасет"):
        # Дешевий префільтр перед json.loads: рядок без підрядка "cs."
        # гарантовано не має категорії cs.* (економить ~80% часу парсингу)
        if "cs." not in line:
            continue
        line = line.strip()
        if not line:
            continue
        paper = json.loads(line)

        abstract = paper.get("abstract", "").strip()
        title    = paper.get("title", "").strip()

        # Пропускаємо записи без анотації або заголовка
        if not abstract or not title:
            continue

        # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
        # Беремо першу як основну
        categories_raw = paper.get("categories", "unknown")
        primary_category = categories_raw.split()[0]

        # Відбираємо лише статті з комп'ютерних наук (див. коментар угорі)
        if not primary_category.startswith("cs."):
            continue

        record = {
            "id":       paper["id"],
            "title":    title.replace("\n", " ").strip(),
            "abstract": abstract.replace("\n", " ").strip(),
            "authors":  format_authors(paper),
            "year":     extract_year(paper),
            "category": primary_category,
        }

        seen_cs += 1
        if len(reservoir) < MAX_RECORDS:
            reservoir.append(record)
        else:
            j = rng.randint(0, seen_cs - 1)
            if j < MAX_RECORDS:
                reservoir[j] = record

# Стабільний порядок: сортуємо вибірку за arXiv id
records = sorted(reservoir, key=lambda r: r["id"])

df = pd.DataFrame(records)
print(f"\nПереглянуто cs.*-статей у снапшоті: {seen_cs}")
print(f"\nЗавантажено статей: {len(df)}")
print("\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print("\nРозподіл за роками:")
print(df["year"].value_counts().sort_index().tail(10))
print("\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
