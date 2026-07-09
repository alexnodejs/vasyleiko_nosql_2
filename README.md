# GoIT NoSQL. Домашнє завдання 2 — семантичний пошук наукових статей arXiv на Pinecone

**Стек:** Pinecone Serverless (Starter, aws/us-east-1) · `allenai/specter2_base` через sentence-transformers · Python 3.13 · rank-bm25 · датасет [Cornell-University/arxiv](https://www.kaggle.com/datasets/Cornell-University/arxiv) з Kaggle.

Побудований пайплайн: 10 000 статей arXiv (категорії `cs.*`) → 768-вимірні нормалізовані ембеддинги → індекс Pinecone з метаданими → чистий семантичний пошук, пошук із фільтрами, порівняння метрик схожості, два варіанти chunking-у та гібридний пошук BM25 + вектор через Reciprocal Rank Fusion.

## Структура репозиторію

```
goit-nosql-hw-2/
├── .env.example            # шаблон: PINECONE_API_KEY (сам .env — у .gitignore)
├── .gitignore              # .env, data/, embeddings/, снапшот arXiv, .venv/
├── README.md               # цей звіт
├── requirements.txt        # залежності з методички + kagglehub (пояснення нижче)
├── scripts/
│   ├── 01_prepare_data.py      # JSONL-снапшот arXiv -> data/arxiv_subset.parquet (10 000 статей)
│   ├── 02_embed.py             # parquet -> ембеддинги specter2_base -> embeddings/embeddings.npy
│   ├── 03_load_to_pinecone.py  # створення індексу arxiv-papers + батчевий upsert з метаданими
│   ├── 04_search.py            # семантичний пошук, фільтри, порівняння cosine/dot/L2
│   ├── 05_chunking.py          # fixed-size vs semantic chunking, індекси arxiv-chunks-*
│   └── 06_hybrid_search.py     # BM25 + векторний пошук + RRF
├── outputs/                # повний stdout кожного скрипту (вставлений і нижче у звіті)
└── screenshots/            # консоль Pinecone: список індексів, сторінка arxiv-papers
```

## Як відтворити з нуля

1. Клонувати репозиторій, створити оточення і поставити залежності:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. Створити `.env` з ключем Pinecone (реєстрація на [pinecone.io](https://www.pinecone.io), розділ **API Keys**):

   ```bash
   cp .env.example .env   # і вписати свій ключ
   ```

3. Завантажити датасет. Канонічний шлях з методички — kaggle CLI (потребує `~/.kaggle/kaggle.json`):

   ```bash
   kaggle datasets download -d Cornell-University/arxiv
   unzip arxiv.zip
   ```

   У мене токена kaggle під рукою не було, тому я скористався `kagglehub`, який уміє завантажувати публічні датасети анонімно (саме тому він доданий у `requirements.txt` понад список з методички):

   ```bash
   .venv/bin/python -c "import kagglehub; print(kagglehub.dataset_download('Cornell-University/arxiv'))"
   ln -s <шлях_з_попередньої_команди>/arxiv-metadata-oai-snapshot.json arxiv-metadata-oai-snapshot.json
   ```

   Результат — файл `arxiv-metadata-oai-snapshot.json` (~5.4 GB JSONL) у корені проєкту.

4. Запустити скрипти послідовно з кореня проєкту:

   ```bash
   .venv/bin/python scripts/01_prepare_data.py
   .venv/bin/python scripts/02_embed.py
   .venv/bin/python scripts/03_load_to_pinecone.py
   .venv/bin/python scripts/04_search.py
   .venv/bin/python scripts/05_chunking.py
   .venv/bin/python scripts/06_hybrid_search.py
   ```

Всі версії залежностей з методички встали без конфліктів (Python 3.13.9, macOS/Apple Silicon); кодування працює на MPS, на CPU буде просто повільніше.

## Частина 1 — Підготовка даних і вибір інструментів

### 1.1. Завантаження і підготовка датасету

> **Чесна примітка про вибірку (свідоме відхилення від методички).** Скрипт з методички бере *перші* 10 000 рядків снапшоту. Але файл відсортований за arXiv id за зростанням, тому перші 10 000 записів — це статті виключно квітня–травня 2007 року, майже вся фізика (`hep-ph`, `astro-ph`, ...). На такій вибірці все найцікавіше в завданні вироджується: фільтр «`cs.LG` за останні 5 років» з частини 3 гарантовано повертає нуль результатів, а демо-запити частини 5 на кшталт `"BERT fine-tuning"` не мають жодної релевантної статті — BERT з'явився 2018 року. Тому мій `01_prepare_data.py` проходить **весь** снапшот (3.09 млн записів) і відбирає 10 000 статей категорій `cs.*` reservoir-семплінгом з фіксованим `seed=42` — вибірка відтворювана, покриває 2007–2026 роки, і всі сценарії завдання працюють як задумано. Решта логіки скрипту (парсинг року з першої версії, форматування авторів, поля запису) — з методички без змін.

Вивід `01_prepare_data.py`:

```text
Читаємо датасет: 3094252it [00:10, 287377.86it/s]

Переглянуто cs.*-статей у снапшоті: 782744

Завантажено статей: 10000

Розподіл за категоріями (топ-10):
category
cs.CV    2010
cs.LG    1707
cs.CL    1060
cs.IT     556
cs.AI     521
cs.RO     496
cs.CR     440
cs.SE     296
cs.NI     260
cs.DS     238
Name: count, dtype: int64

Розподіл за роками:
year
2017     367
2018     431
2019     540
2020     690
2021     751
2022     848
2023     981
2024    1397
2025    1609
2026    1074
Name: count, dtype: int64

Приклад запису:
{'id': '0704.1829', 'title': 'On-line Chain Partitions of Up-growing Semi-orders', 'abstract': 'On-line chain partition is a two-player game between Spoiler and Algorithm. Spoiler presents a partially ordered set, point by point. Algorithm assigns incoming points (immediately and irrevocably) to the chains which constitute a chain partition of the order. The value of the game for orders of width $w$ is a minimum number $\\fVal(w)$ such that Algorithm has a strategy using at most $\\fVal(w)$ chains on orders of width at most $w$. We analyze the chain partition game for up-growing semi-orders. Surprisingly, the golden ratio comes into play and the value of the game is $\\lfloor\\frac{1+\\sqrt{5}}{2}\\; w \\rfloor$.', 'authors': 'Felsner Stefan, Kloch Kamil, Matecki Grzegorz, Micek Piotr', 'year': 2007, 'category': 'cs.DM'}

Збережено в data/arxiv_subset.parquet
```

У вибірці домінують `cs.CV`, `cs.LG` і `cs.CL` — це чесно відображає структуру самого arXiv останніх років, де комп'ютерний зір і машинне навчання генерують найбільше статей.

### 1.2. Вибір інструментів — відповіді на теоретичні питання

#### Pinecone проти Qdrant і Chroma: модель розгортання, ліцензія, продуктивність

Три бази, які я порівнював, відрізняються насамперед не швидкістю ANN-пошуку, а тим, хто відповідає за інфраструктуру. Pinecone — це закритий пропрієтарний managed-сервіс: вихідного коду немає, self-host неможливий у принципі, ти отримуєш API-ключ і serverless-індекс, який провайдер сам шардить і масштабує. Плата за це — vendor lock-in і обмеження тарифу: на Starter доступний лише один регіон aws/us-east-1 (саме тому мій `arxiv-papers` живе там, а не ближче до Європи), а serverless-статистика eventually consistent — у скрипті `03_load_to_pinecone.py` мені довелося опитувати `describe_index_stats()` у циклі, бо одразу після upsert лічильник векторів може відставати. Qdrant — повна протилежність: open-source під Apache-2.0, ядро на Rust, розгортається одним docker-контейнером on-prem або через їхній managed Qdrant Cloud. Rust дає йому передбачувано низькі латентності на великих колекціях, плюс тонкий контроль над HNSW-параметрами, квантизацією і payload-фільтрами. Chroma — теж Apache-2.0, але з іншою філософією: embedded-first бібліотека на Python, яка працює прямо в процесі застосунку і зберігає дані локально, тобто це скоріше «SQLite для векторів», ніж окремий сервер.

Сценарії для себе я розділив би так. Pinecone беру, коли хочу нуль DevOps і швидкий шлях від прототипа до продакшену: у цьому завданні 10 000 векторів залилися 50 батчами приблизно за 49 секунд, і я не підняв жодного контейнера — весь «деплой» звівся до `create_index` з чотирма параметрами. Qdrant обрав би, коли дані не можуть покидати периметр компанії (self-host на своєму залізі), коли важлива ліцензійна чистота без пропрієтарних залежностей або коли потрібно руками тюнити індекс під конкретний профіль навантаження. Chroma — для локальних RAG-пайплайнів, ноутбуків із експериментами і навчальних проєктів, де вся колекція влазить у пам'ять лептопа: піднімати під таке окремий сервер, а тим більше платити за SaaS, просто немає сенсу. Іронія в тому, що для домашки на 10к векторів Chroma технічно вистачило б з головою — але завдання було саме про managed-сервіс, і досвід із квотами, регіонами й консистентністю serverless виявився кориснішим за ще один локальний запуск.

#### Чому specter2_base, а не універсальна all-MiniLM-L6-v2

Головний аргумент — сигнал, на якому модель навчалася. Картка `allenai/specter2_base` каже прямо: "SPECTER2 is the successor to SPECTER and is capable of generating task specific embeddings for scientific tasks when paired with adapters" («SPECTER2 — наступник SPECTER, здатний генерувати специфічні для задачі ембеддинги для наукових задач у парі з адаптерами»). Модель дотренована з `allenai/scibert` "on citation links between papers» — на цитуваннях між статтями — у межах бенчмарка SciRepEval (Singh et al., "SciRepEval: A Multi-Format Benchmark for Scientific Document Representations", 2022), який покриває чотири формати задач: Classification, Regression, Proximity (Retrieval) і Adhoc Search. Цитування — це, по суті, розмітка релевантності, зроблена самими науковцями: якщо стаття A цитує статтю B, вони пов'язані саме в тому сенсі, який мені потрібен для «знайди схожі роботи». MiniLM такого сигналу не бачила: це 384-вимірна універсальна модель, навчена на парах загальних текстів (форуми, QA, дублікати питань), і на запиті типу "reinforcement learning" вона розрізняє тексти за загальною семантикою, але не за науковою спорідненістю.

Другий аргумент — формат входу. Приклад коду з картки конкатенує назву й анотацію через sep-токен: `d['title'] + tokenizer.sep_token + (d.get('abstract') or '')` — а це рівно ті два поля, які я маю в arXiv-метаданих. Тобто мої дані збігаються з навчальним форматом моделі один в один, і в `02_embed.py` я збираю тексти так само: `title + " [SEP] " + abstract`. Ціна питання — розмірність і час: 768 вимірів проти 384 означає вдвічі більше пам'яті в індексі, а кодування 10 000 текстів на Apple MPS зайняло 75.1 с (157 батчів по 64, ~2.1 it/s) — MiniLM відпрацювала б помітно швидше. Для наукового пошуку я вважаю цей розмін виправданим: у моїх прогонах топ-1 за запитом "teaching machines to recognize objects in pictures" має скор 0.86, і видача складається з робіт про розпізнавання і реконструкцію об'єктів, а не з випадкових текстів зі словом "recognize". Чесна примітка: картка радить "To get the best performance on a downstream task type please load the associated adapter with the base model" — для retrieval це proximity-адаптер `allenai/specter2` ("Encode papers as queries and candidates eg. Link Prediction, Nearest Neighbor Search"). Я свідомо взяв base без адаптера, бо sentence-transformers не підвантажує adapter-ваги з коробки, а якість base на моїх запитах виявилася достатньою; це задокументоване спрощення, а не випадковість.

#### Рекомендована метрика схожості: що каже картка і що обрав я

Чесна відповідь: явної рекомендації метрики в картці моделі немає — я перечитав її спеціально під це питання. Більше того, там є нюанс, який легко пропустити: канонічний код картки бере ембеддинг з CLS-токена (`last_hidden_state[:, 0, :]`), а sentence-transformers, не знайшовши готової конфігурації, обгортає base-модель mean pooling — про що чесно попереджає рядком "No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling" на початку кожного мого прогону. Тобто мої вектори — це не «канонічні» SPECTER2-ембеддинги, а mean-pooling-варіант. Для пошуку це не проблема, бо критична річ інша: запит і документи мають проходити через ідентичний пайплайн, і в мене вони проходять — одна модель, один pooling, одна нормалізація і в `02_embed.py`, і в пошукових скриптах.

Cosine я обрав із трьох міркувань. По-перше, я скрізь кодую з `normalize_embeddings=True`, і скрипт це верифікує: L2-норма першого ембеддинга в моєму прогоні — рівно 1.000000. На одиничних векторах cosine і dot product дають ідентичне ранжування (косинус і є скалярним добутком нормованих векторів), а евклідова відстань пов'язана з ними монотонно — тож вибір між ними для мене був радше питанням семантичної прозорості скорів: cosine у діапазоні [-1, 1] легко читати очима, ті самі 0.86 у видачі одразу щось означають. По-друге, задача proximity/nearest neighbor search, під яку навчалася SPECTER2, — це за своєю природою порівняння напрямків векторів, а не їхніх довжин. По-третє, і це найважливіше практично: у Pinecone метрика фіксується в момент `create_index(name=..., dimension=768, metric="cosine", ...)` і змінити її для існуючого індексу неможливо — ані через API, ані через консоль. Захотів перейти на dot product — видаляй індекс, створюй новий і заливай усі вектори заново. У моєму масштабі це ще терпимо (близько 50 с на upsert, плюс 75 с на перекодування, якщо міняти й нормалізацію), але на мільйонах векторів така «зміна налаштування» перетворюється на повноцінну міграційну операцію. Тому рішення про метрику я приймав до створення індексу, разом із рішенням про нормалізацію — це одна зв'язана пара, а не два незалежні перемикачі.

### 1.3. Отримання ембеддингів

`02_embed.py` збирає тексти у форматі `title + " [SEP] " + abstract` (той самий формат, на якому навчалась SPECTER2), кодує їх батчами по 64 з нормалізацією і зберігає масив `(10000, 768)` у `embeddings/embeddings.npy`. На Apple MPS 10 000 текстів кодуються за 75 секунд.

Вивід `02_embed.py`:

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
======================================================================
=== Завантаження даних ===
Завантажено записів: 10000
======================================================================
=== Підготовка текстів ===
Підготовлено текстів: 10000
======================================================================
=== Завантаження моделі ===
Пристрій: mps
======================================================================
=== Кодування ===

Batches: 100%|██████████| 157/157 [01:14<00:00,  2.10it/s]
Час кодування: 75.1 с (1.3 хв)
======================================================================
=== Перевірка результату ===
Оброблено текстів: 10000
Розмірність ембеддингів: 768
L2-норма першого ембеддинга: 1.000000
======================================================================
=== Збереження ===
Збережено у embeddings/embeddings.npy
```

Рядок про «No sentence-transformers model found... Creating a new one with mean pooling» — очікувана поведінка: у `specter2_base` немає готової конфігурації sentence-transformers, тож бібліотека сама обгортає модель mean pooling-ом (деталі — у відповіді про метрику вище).

### Відповідь на теоретичне питання частини 1.3

**Чому для нормалізованих ембеддингів косинусна схожість еквівалентна скалярному добутку?**

Тут все зводиться до самого означення косинусної схожості. Для двох векторів a і b вона рахується так:

```
cos(a, b) = (a · b) / (||a|| · ||b||)
```

тобто це скалярний добуток, поділений на добуток довжин векторів. Знаменник тут потрібен лише для того, щоб прибрати вплив масштабу: без нього довший вектор автоматично здавався б "схожішим" на все підряд. Але якщо обидва вектори вже мають одиничну L2-норму, тобто ||a|| = ||b|| = 1, знаменник перетворюється на 1 · 1 = 1, і формула вироджується в cos(a, b) = a · b. Ділення просто зникає — косинусна схожість і скалярний добуток стають однією й тією самою величиною, а не приблизно рівними. Це не абстрактна теорія, а прямий наслідок того, що я зробив у `scripts/02_embed.py`: при кодуванні я передав `normalize_embeddings=True`, і sentence-transformers після mean pooling поділила кожен вектор на його довжину. Перевірку я вивів явно — у `outputs/02_embed.txt` L2-норма першого ембеддинга дорівнює рівно 1.000000, тож для будь-якої пари моїх 768-вимірних векторів знаменник у формулі гарантовано одиничний. Практичний сенс цього для Pinecone теж цілком відчутний: індекс `arxiv-papers` створений з метрикою cosine, і на нормалізованих векторах движку достатньо порахувати один dot product на пару — 768 множень і додавань — без двох додаткових обчислень норм і ділення. На моїх масштабах (10 000 векторів, які закодувалися за 75.1 с на Apple MPS) різниця в швидкості пошуку непомітна оку, але сама гарантія важлива: score, який повертає Pinecone, — це чистий косинус у діапазоні, де 1.0 означає ідентичний напрямок вектора, і його можна напряму порівнювати між різними запитами. Заодно нормалізація "склеює" метрики між собою: на одиничних векторах cosine, dot product і навіть евклідова відстань монотонно узгоджені (бо ||a − b||² = 2 − 2·(a·b)), тож вибір метрики при створенні індексу перестає бути питанням, на якому можна випадково зламати результати.

## Частина 2 — Завантаження даних і метадані

`03_load_to_pinecone.py` створює serverless-індекс `arxiv-papers` (768 вимірів, метрика cosine, aws/us-east-1 — єдиний доступний регіон на Starter), чекає його готовності і заливає 10 000 векторів батчами по 200 з метаданими: `arxiv_id`, `title`, `abstract` (обрізаний до 500 символів), `authors` (до 200 символів), `year`, `category`.

Чому abstract обрізається: Pinecone обмежує метадані одного вектора 40 КБ, тому повний текст анотації живе у parquet-файлі і підтягується за позиційним індексом з id вектора (`paper_<i>`) вже після пошуку — саме так роблять скрипти 04–06. Окремий нюанс, на який я наступив би без перевірки: Pinecone не приймає `None` у метаданих (ключ треба просто не класти) і не серіалізує numpy-типи, тож `year` явно приводиться до нативного `int`.

Ще одна дрібниця serverless-тарифу: статистика індексу оновлюється не миттєво (eventual consistency), тому наприкінці скрипт не просто читає `describe_index_stats()`, а опитує його в циклі, поки лічильник не досягне очікуваних 10 000.

Вивід `03_load_to_pinecone.py`:

```text
======================================================================
=== Підключення до Pinecone та створення індексу ===
Створюємо індекс 'arxiv-papers' (dim=768, metric=cosine)
Індекс 'arxiv-papers' готовий до роботи
======================================================================
=== Завантаження даних та ембеддингів ===
Записів у parquet: 10000, ембеддингів: (10000, 768)
======================================================================
=== Формування векторів з метаданими ===
Підготовлено векторів: 10000
======================================================================
=== Завантаження у Pinecone батчами ===

Upsert: 100%|██████████| 50/50 [00:49<00:00,  1.01it/s]
======================================================================
=== Перевірка кількості векторів в індексі ===
Всього векторів в індексі 'arxiv-papers': 10000
```

Після завантаження в консолі Pinecone видно всі три індекси проєкту (чанкові з'являються у частині 4): `arxiv-papers`, `arxiv-chunks-fixed`, `arxiv-chunks-semantic` — усі AWS us-east-1, Dense, 768 вимірів; використання квот Starter мізерне (~39K з 2M write units за весь пайплайн):

![Список індексів у консолі Pinecone](screenshots/pinecone_01_indexes.png)

Сторінка індексу `arxiv-papers` підтверджує Record count 10 000, а вбудований браузер записів показує вектор `paper_0` з усіма метаданими (arxiv_id `0704.1829` — той самий приклад запису, що надрукував `01_prepare_data.py`):

![Індекс arxiv-papers: 10 000 записів і метадані paper_0](screenshots/pinecone_02_arxiv_papers.png)

## Частина 3 — Пошукові запити

`04_search.py` виконує три блоки: чистий семантичний пошук за запитом `"teaching machines to recognize objects in pictures"`, два фільтрованих пошуки за запитом `"reinforcement learning"` (A: `category = cs.LG` і `year >= 2022`; B: `year < 2015`, будь-яка категорія) з порівнянням проти нефільтрованої видачі, і локальне порівняння метрик cosine / dot product / L2 по всіх 10 000 ембеддингах.

Вивід `04_search.py`:

<details>
<summary>Повний вивід <code>outputs/04_search.txt</code> (розгорнути)</summary>

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
======================================================================
=== Підключення до Pinecone та завантаження моделі ===
Пристрій для моделі: mps
Завантажено 10000 статей з data/arxiv_subset.parquet
======================================================================
=== Чистий семантичний пошук ===
Запит: 'teaching machines to recognize objects in pictures'

  1. [score=0.8601] Visual Character Recognition using Artificial Neural Networks
     категорія: cs.NE, рік: 2005, id: paper_9953
     анотація: The recognition of optical characters is known to be one of the earliest applications of Artificial Neural Networks, which partially emulate human thinking in the domain of artificial intelligence. In...
  2. [score=0.8572] Object Learning and Robust 3D Reconstruction
     категорія: cs.CV, рік: 2025, id: paper_7666
     анотація: In this thesis we discuss architectural designs and training methods for a neural network to have the ability of dissecting an image into objects of interest without supervision. The main challenge in...
  3. [score=0.8526] Algebraic Expression of Subjective Spatial and Temporal Patterns
     категорія: cs.LG, рік: 2018, id: paper_1755
     анотація: Universal learning machine is a theory trying to study machine learning from mathematical point of view. The outside world is reflected inside an universal learning machine according to pattern of inc...
  4. [score=0.8507] A Neural Representation of Sketch Drawings
     категорія: cs.NE, рік: 2017, id: paper_1323
     анотація: We present sketch-rnn, a recurrent neural network (RNN) able to construct stroke-based drawings of common objects. The model is trained on thousands of crude human-drawn images representing hundreds o...
  5. [score=0.8490] Sketch-Inspector: a Deep Mixture Model for High-Quality Sketch   Generation of Cats
     категорія: cs.CV, рік: 2020, id: paper_3155
     анотація: With the involvement of artificial intelligence (AI), sketches can be automatically generated under certain topics. Even though breakthroughs have been made in previous studies in this area, a relativ...
======================================================================
=== Пошук з фільтрацією ===

Запит: 'reinforcement learning'
Приклад A: category = cs.LG, year >= 2022
  1. [score=0.8646] Evolutionary Discovery of Reinforcement Learning Algorithms via Large Language Models
     категорія: cs.LG, рік: 2026, id: paper_9288
  2. [score=0.8621] Model predictive control-based value estimation for efficient   reinforcement learning
     категорія: cs.LG, рік: 2023, id: paper_5624
  3. [score=0.8620] Equivariant Reinforcement Learning for Quadrotor UAV
     категорія: cs.LG, рік: 2022, id: paper_4367
  4. [score=0.8587] Resource Governance in Networked Systems via Integrated Variational   Autoencoders and Reinforcement Learning
     категорія: cs.LG, рік: 2024, id: paper_6970
  5. [score=0.8584] Embedding Contextual Information through Reward Shaping in Multi-Agent   Learning: A Case Study from Google Football
     категорія: cs.LG, рік: 2023, id: paper_5054

Приклад B: year < 2015 (будь-яка категорія)
  1. [score=0.8249] Idiotypic Immune Networks in Mobile Robot Control
     категорія: cs.NE, рік: 2008, id: paper_34
  2. [score=0.8236] Tandem halving problems by DCJ
     категорія: cs.DS, рік: 2012, id: paper_332
  3. [score=0.8203] Free-configuration Biased Sampling for Motion Planning: Errata
     категорія: cs.RO, рік: 2013, id: paper_570
  4. [score=0.8174] Adaptive Stochastic Resource Control: A Machine Learning Approach
     категорія: cs.LG, рік: 2014, id: paper_601
  5. [score=0.8127] Imitation of Life: Advanced system for native Artificial Evolution
     категорія: cs.NE, рік: 2011, id: paper_230

Без фільтра (базова лінія для порівняння):
  1. [score=0.8705] Macro Action Reinforcement Learning with Sequence Disentanglement using   Variational Autoencoder
     категорія: cs.LG, рік: 2019, id: paper_2119
  2. [score=0.8680] SIBRE: Self Improvement Based REwards for Adaptive Feedback in   Reinforcement Learning
     категорія: cs.LG, рік: 2020, id: paper_2728
  3. [score=0.8677] Experience enrichment based task independent reward model
     категорія: cs.AI, рік: 2017, id: paper_1362
  4. [score=0.8647] Evolutionary Discovery of Reinforcement Learning Algorithms via Large Language Models
     категорія: cs.LG, рік: 2026, id: paper_9288
  5. [score=0.8640] A Domain-Knowledge-Aided Deep Reinforcement Learning Approach for Flight   Control Design
     категорія: cs.AI, рік: 2019, id: paper_2352

Порівняння видач (перетин id у топ-5):
  A (cs.LG, >=2022)  та без фільтра: 1 спільних
  B (<2015)          та без фільтра: 0 спільних
  A                  та B:           0 спільних
Висновок: фільтр за роком повністю або майже повністю змінює видачу — семантично найближчі статті розкидані за роками, тому часовий зріз витісняє їх іншими, менш близькими, але релевантними умовам фільтра.
======================================================================
=== Порівняння метрик схожості локально ===
Запит: 'teaching machines to recognize objects in pictures'
Локальні ембедінги: (10000, 768)

Топ-5 за cosine similarity (більше = краще):
  1. [cos=0.8601] Visual Character Recognition using Artificial Neural Networks
  2. [cos=0.8572] Object Learning and Robust 3D Reconstruction
  3. [cos=0.8526] Algebraic Expression of Subjective Spatial and Temporal Patterns
  4. [cos=0.8507] A Neural Representation of Sketch Drawings
  5. [cos=0.8490] Sketch-Inspector: a Deep Mixture Model for High-Quality Sketch   Generation of Cats

Топ-5 за dot product (більше = краще):
  1. [dot=0.8601] Visual Character Recognition using Artificial Neural Networks
  2. [dot=0.8572] Object Learning and Robust 3D Reconstruction
  3. [dot=0.8526] Algebraic Expression of Subjective Spatial and Temporal Patterns
  4. [dot=0.8507] A Neural Representation of Sketch Drawings
  5. [dot=0.8490] Sketch-Inspector: a Deep Mixture Model for High-Quality Sketch   Generation of Cats

Топ-5 за L2-відстанню (менше = краще):
  1. [L2=0.5290] Visual Character Recognition using Artificial Neural Networks
  2. [L2=0.5344] Object Learning and Robust 3D Reconstruction
  3. [L2=0.5430] Algebraic Expression of Subjective Spatial and Temporal Patterns
  4. [L2=0.5465] A Neural Representation of Sketch Drawings
  5. [L2=0.5495] Sketch-Inspector: a Deep Mixture Model for High-Quality Sketch   Generation of Cats

Порівняння трьох топ-5 (id вектора за рангом):
  ранг  cosine        dot           L2
  1     paper_9953    paper_9953    paper_9953
  2     paper_7666    paper_7666    paper_7666
  3     paper_1755    paper_1755    paper_1755
  4     paper_1323    paper_1323    paper_1323
  5     paper_3155    paper_3155    paper_3155

Cosine та dot дають ідентичний топ-5 (з порядком): True
L2 дає той самий порядок, що й cosine: True
Висновок: для L2-нормованих векторів усі три метрики еквівалентні за ранжуванням — dot product дорівнює cosine, а L2-відстань монотонно спадає зі зростанням cosine, тому вибір метрики впливає лише на інтерпретацію числових значень, а не на порядок результатів.
======================================================================
Частину 3 завершено.
```

</details>

Що тут варто прокоментувати. Чистий семантичний пошук знайшов статті про розпізнавання символів, реконструкцію об'єктів і скетчі — при тому, що запит сформульований побутовою мовою і не має спільних ключових слів з назвами знайдених робіт. Фільтр A (свіжий `cs.LG`) перетнувся з нефільтрованою видачею лише на одному документі, фільтр B (до 2015) — на жодному: часовий зріз повністю переформатовує топ, бо семантично найближчі статті розкидані за роками. Це і є практичний сенс метадатних фільтрів — вони відсікають простір пошуку *до* ранжування за схожістю.

### Відповіді на теоретичні питання

Порівняння метрик я робив локально в `scripts/04_search.py`: сам індекс у Pinecone Starter створений з фіксованою метрикою cosine, і поміняти її на льоту не можна, тому я взяв матрицю всіх 10 000 ембедінгів (10000, 768) і той самий запит `'teaching machines to recognize objects in pictures'`, порахувавши три ранжування на ідентичних даних через numpy. Повний вивід — в `outputs/04_search.txt`.

#### 1. Чи збігаються топ-5 результатів для cosine similarity та dot product?

У моєму прогоні збіглися повністю, аж до порядку: обидві метрики видали `paper_9953` (Visual Character Recognition using Artificial Neural Networks), `paper_7666` (Object Learning and Robust 3D Reconstruction), `paper_1755` (Algebraic Expression of Subjective Spatial and Temporal Patterns), `paper_1323` (A Neural Representation of Sketch Drawings) і `paper_3155` (Sketch-Inspector) — і навіть числові скори ідентичні до четвертого знака: 0.8601, 0.8572, 0.8526, 0.8507, 0.8490. Це не збіг і не «приблизно однакові» результати, а математична тотожність: я всюди кодую з `normalize_embeddings=True`, тобто кожен вектор має одиничну довжину, а cosine — це dot product, поділений на добуток норм. Коли обидві норми дорівнюють одиниці, знаменник зникає і формули стають однією й тією ж операцією. У коді це видно буквально: рядки `cosine_scores = X @ q` і `dot_scores = X @ q` ідентичні, бо ділити нема на що. Тому й перевірка `list(top_cosine) == list(top_dot)` повернула `True` без жодних округлень чи допусків.

#### 2. Чи відрізняються результати для евклідової відстані?

Порядок знову той самий: L2 поставила ті ж п'ять статей у тій самій послідовності, лише з «перевернутими» числами — 0.5290, 0.5344, 0.5430, 0.5465, 0.5495, де менше означає краще. Причина — жорсткий монотонний зв'язок між метриками на одиничній сфері: для нормованих векторів ||a − b||² = ||a||² + ||b||² − 2⟨a,b⟩ = 2 − 2·cos(a,b). Квадрат відстані — це лінійна спадна функція від косинуса, тож більший косинус автоматично означає меншу відстань, і жодна пара документів не може помінятися місцями. Я перевірив це прямо на своїх числах: √(2 − 2·0.8601) = 0.5290 — точнісінько L2-відстань до першого результату з виводу. Тобто відрізняється тільки шкала й інтерпретація значень (близькість проти відстані), а ранжування — і отже, те, що реально бачить користувач пошуку, — незмінне. Для мене практичний висновок такий: поки вектори нормовані, вибір між cosine, dot і L2 в конфігурації індексу — питання зручності читання скорів, а не якості видачі.

#### 3. Що було б, якби ембедінги не були нормалізовані?

Уся ця еквівалентність трималася б рівно до моменту, коли я прибрав би `normalize_embeddings=True`. Cosine єдиний залишився б незмінним — він за означенням ділить на норми і бачить лише кут між векторами. А от dot product почав би винагороджувати довжину: ⟨a,b⟩ = ||a||·||b||·cos(a,b), тож документ із більшою нормою ембедінга обганяв би кутово ближчий, але «коротший». У сирих виходах трансформерних моделей норма корелює з властивостями тексту (довжина, насиченість частотними токенами), тому топ-5 систематично зсунувся б до анотацій, які просто дають довший вектор, а не до найрелевантніших. L2 зіпсувалася б інакше: формула ||a − b||² = ||a||² + ||b||² − 2⟨a,b⟩ більше не спрощується, і відстань змішує кут із довжинами обох векторів — три метрики дали б три різні топи. Для Pinecone це критично ще й з іншого боку: мій індекс `arxiv-papers` створений з `metric="cosine"`, і якби я вантажив ненормовані вектори, локальні dot-скори перестали б відповідати тому, що повертає сервер, а порівнювати чи відлагоджувати видачу стало б неможливо. Саме тому нормалізація в мене прошита в обох точках — і при кодуванні корпусу в `02_embed.py`, і при кодуванні запиту в `04_search.py`: узгодженість пайплайна з метрикою індексу важливіша, ніж вибір самої метрики.

## Частина 4 — Chunking

`05_chunking.py` бере 30 статей з найдовшими анотаціями (294–482 слова), нарізає кожну двома стратегіями — fixed-size (вікно 80 слів, перекриття 20) і semantic (цілі речення, жадібно накопичені до 80 слів) — і завантажує чанки у два окремі індекси `arxiv-chunks-fixed` (156 чанків) та `arxiv-chunks-semantic` (148 чанків). Для ідемпотентності чанкові індекси перед завантаженням перестворюються з нуля. Наприкінці — порівняльний пошук за двома тестовими запитами по обох індексах.

Вивід `05_chunking.py`:

<details>
<summary>Повний вивід <code>outputs/05_chunking.txt</code> (розгорнути)</summary>

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
======================================================================
=== Крок 1: відбір статей з найдовшими анотаціями ===
Відібрано 30 статей з найдовшими анотаціями.
Довжина анотацій (слів): мін=294, макс=482, середня=309.7
======================================================================
=== Крок 2: нарізання анотацій двома стратегіями ===
Fixed-size: 156 чанків, semantic: 148 чанків.
======================================================================
=== Крок 3: обчислення ембедингів чанків ===
Пристрій: mps

Batches: 100%|██████████| 5/5 [00:00<00:00,  6.36it/s]

Batches: 100%|██████████| 5/5 [00:00<00:00, 12.02it/s]
======================================================================
=== Крок 4: створення індексів та завантаження чанків ===
Створюю індекс 'arxiv-chunks-fixed'...
Індекс 'arxiv-chunks-fixed' готовий.
Створюю індекс 'arxiv-chunks-semantic'...
Індекс 'arxiv-chunks-semantic' готовий.

Upsert (arxiv-chunks-fixed): 100%|██████████| 2/2 [00:02<00:00,  1.24s/it]

Upsert (arxiv-chunks-semantic): 100%|██████████| 2/2 [00:02<00:00,  1.26s/it]
Очікую узгодження статистики індексів...
  arxiv-chunks-fixed: 156/156 векторів
  arxiv-chunks-semantic: 148/148 векторів
======================================================================
=== Крок 5: статистика чанків за стратегіями ===
fixed-size: всього чанків = 156, середня довжина = 75.7 слів
semantic: всього чанків = 148, середня довжина = 62.8 слів

Приклад розрізаного речення (стаття paper_5476, стратегія fixed):
  кінець чанка 0:   ...scale is developed using an agent-based model. The model integrates
  початок чанка 1:  interdisciplinary approach simulating pedestrians' evacuation during earthquakes at the city...
  Речення обірване на межі вікна — semantic-стратегія такого не допускає.
======================================================================
=== Крок 6: порівняльний пошук по чанкових індексах ===

Запит: 'deep learning for image recognition'
  --- Індекс: arxiv-chunks-fixed ---
  1. [0.8521] On Inductive Biases for Machine Learning in Data Constrained Settings
     чанк №0: Learning with limited data is one of the biggest problems of machine learning. Current approaches to this issue consist in learning general representa...
  2. [0.8398] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №0: Deep neural networks (DNNs) are being increasingly used to make predictions from functional magnetic resonance imaging (fMRI) data. However, they are ...
  3. [0.8378] Natural Language Person Search Using Deep Reinforcement Learning
     чанк №1: of images for video surveillance applications (S.Li et.al). We see (Fu.et al) provides an end to end approach for object-based retrieval using deep re...
  4. [0.8347] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №2: information, as ground truth is not always available. In this paper, we review a variety of methods for producing gradient-based saliency maps, and pr...
  5. [0.8342] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №4: widely in interpretability, in both in synthetic and HCP fMRI data. Strikingly, even when DNN and linear models decode at comparable levels of perform...
  --- Індекс: arxiv-chunks-semantic ---
  1. [0.8427] On Inductive Biases for Machine Learning in Data Constrained Settings
     чанк №0: Learning with limited data is one of the biggest problems of machine learning. Current approaches to this issue consist in learning general representa...
  2. [0.8420] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №0: Deep neural networks (DNNs) are being increasingly used to make predictions from functional magnetic resonance imaging (fMRI) data. However, they are ...
  3. [0.8404] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №2: In this paper, we review a variety of methods for producing gradient-based saliency maps, and present a new adversarial training method we developed t...
  4. [0.8376] On Inductive Biases for Machine Learning in Data Constrained Settings
     чанк №2: Our approach falls under the hood of "inductive biases", which can be defined as hypothesis on the data at hand restricting the space of models to exp...
  5. [0.8373] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №4: Strikingly, even when DNN and linear models decode at comparable levels of performance, DNN saliency maps score higher on interpretability than linear...

Запит: 'optimization of neural network training'
  --- Індекс: arxiv-chunks-fixed ---
  1. [0.8201] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №2: information, as ground truth is not always available. In this paper, we review a variety of methods for producing gradient-based saliency maps, and pr...
  2. [0.8145] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №0: Deep neural networks (DNNs) are being increasingly used to make predictions from functional magnetic resonance imaging (fMRI) data. However, they are ...
  3. [0.8136] On Inductive Biases for Machine Learning in Data Constrained Settings
     чанк №1: yet solve common problems of deep learning such as model interpretability or the overall need for data. This thesis explores a different answer to the...
  4. [0.8120] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №4: widely in interpretability, in both in synthetic and HCP fMRI data. Strikingly, even when DNN and linear models decode at comparable levels of perform...
  5. [0.8083] Deep Reinforcement Learning Methods for Structure-Guided Processing Path   Optimization
     чанк №0: A major goal of materials design is to find material structures with desired properties and in a second step to find a processing path to reach one of...
  --- Індекс: arxiv-chunks-semantic ---
  1. [0.8278] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №2: In this paper, we review a variety of methods for producing gradient-based saliency maps, and present a new adversarial training method we developed t...
  2. [0.8161] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №0: Deep neural networks (DNNs) are being increasingly used to make predictions from functional magnetic resonance imaging (fMRI) data. However, they are ...
  3. [0.8112] Improving the Interpretability of fMRI Decoding using Deep Neural   Networks and Adversarial Robustness
     чанк №4: Strikingly, even when DNN and linear models decode at comparable levels of performance, DNN saliency maps score higher on interpretability than linear...
  4. [0.8094] On Inductive Biases for Machine Learning in Data Constrained Settings
     чанк №2: Our approach falls under the hood of "inductive biases", which can be defined as hypothesis on the data at hand restricting the space of models to exp...
  5. [0.8067] Deep Reinforcement Learning Methods for Structure-Guided Processing Path   Optimization
     чанк №0: A major goal of materials design is to find material structures with desired properties and in a second step to find a processing path to reach one of...
======================================================================
Частину 4 (chunking) завершено.
```

</details>

### Відповіді на теоретичні питання

Для експериментів я взяв 30 статей з найдовшими анотаціями вибірки (від 294 до 482 слів, у середньому 309.7) — на коротких текстах chunking просто не має що показати. Кожну анотацію я нарізав двома стратегіями: fixed-size (вікно 80 слів з перекриттям 20) та semantic (жадібне накопичення цілих речень до ліміту 80 слів). Вийшло 156 fixed-чанків із середньою довжиною 75.7 слова проти 148 semantic-чанків по 62.8 слова. Обидва набори я завантажив у окремі індекси `arxiv-chunks-fixed` та `arxiv-chunks-semantic` і прогнав по них однакові запити — повний вивід лежить в `outputs/05_chunking.txt`.

#### Яка стратегія дає більш осмислені чанки?

У моєму прогоні semantic виграє, і це видно неозброєним оком прямо у видачах. По запиту "deep learning for image recognition" третім результатом fixed-індексу прийшов чанк №1 статті про person search, який починається з "of images for video surveillance applications (S.Li et.al)..." — це хвіст речення, розрізаного вікном, і без попереднього чанка незрозуміло, про які взагалі images йдеться. У semantic-індексі на тій самій позиції стоїть чанк, що відкривається повноцінним "In this paper, we review a variety of methods for producing gradient-based saliency maps..." — його можна читати як самостійний абзац. Той самий контраст повторюється і в fixed-чанку №2 статті про fMRI, який стартує обірваним "information, as ground truth is not always available": semantic-версія цього ж фрагмента починається з початку речення. За числами різниця скромна (топ-1 по першому запиту 0.8521 у fixed проти 0.8427 у semantic, по другому вже semantic попереду: 0.8278 проти 0.8201), але якість читається не в скорах, а в тому, що semantic-чанки — це завершені думки, які можна показати користувачеві як сніпет без сорому. Ціна питання — трохи менша й нерівномірніша довжина чанків (62.8 слова в середньому проти 75.7), бо межі речень не вирівнюються під вікно ідеально.

#### Чи є випадки розрізаних речень і як це впливає на ембеддинги?

Так, і скрипт їх спеціально виловлює. У статті paper_5476 fixed-вікно розрізало речення рівно посередині: чанк 0 закінчується на "...scale is developed using an agent-based model. The model integrates", а чанк 1 підхоплює "interdisciplinary approach simulating pedestrians' evacuation during earthquakes at the city...". Тобто підмет і присудок опинилися в одному векторі, а додаток з усією конкретикою — в іншому. Для ембеддингів це прямий удар: SPECTER2 через sentence-transformers робить mean pooling по токенах, тобто вектор чанка — це усереднення представлень усіх його слів. Обірваний хвіст "interdisciplinary approach simulating pedestrians' evacuation..." кодується без контексту початку речення, тому модель усереднює токени, які граматично ні до чого не прив'язані — виходить вектор про "щось міждисциплінарне з евакуацією", хоча стаття про agent-based модель. Схожість такого чанка з релевантним запитом падає або, що гірше, шумить: обривок може випадково зматчитися з нерелевантним запитом просто тому, що в ньому лишилися "смачні" ключові слова без стримувального контексту. Саме це я і бачив у видачі fixed-індексу з чанком "of images for video surveillance applications" — він потрапив у топ-3 зі скором 0.8378, хоча як самостійний фрагмент тексту він неповноцінний. Semantic-стратегія таких ситуацій не допускає за побудовою: межі чанків проходять тільки між реченнями.

#### Як розмір overlap впливає на кількість чанків і покриття тексту?

Арифметика тут проста: крок вікна дорівнює size мінус overlap, тож для моїх 80/20 крок — 60 слів, і текст із N слів дає приблизно N/60 чанків замість N/80 без перекриття. Це плюс третина чанків: на моїх 30 анотаціях (сумарно близько 9300 слів) без overlap вийшло б орієнтовно 117 чанків, а з overlap 20 я отримав 156 — і кожен зайвий чанк це ще один вектор на 768 float32, який треба закодувати, завантажити upsert-ом і зберігати в Pinecone. Навіщо тоді overlap взагалі? Без нього думка, що припала точно на межу вікна, розрізається навпіл і не потрапляє цілою в жоден чанк — обидва векторні представлення виходять покаліченими, і запит по цій думці не знайде нічого. Перекриття у 20 слів гарантує, що фраза з околиці межі повністю живе хоча б в одному з двох сусідніх чанків. Тобто overlap — це чистий компроміс: більше перекриття дає краще покриття межових думок і вищий recall, але лінійно роздуває індекс і уповільнює завантаження; overlap 0 дешевший, але ризикує "загубити" саме той фрагмент, заради якого користувач шукає. Мої 20 слів на вікно у 80 (25%) — досить типовий баланс, і на практиці він же частково компенсував проблему розрізаних речень: покалічений хвіст із чанка 1 зазвичай цілим лежить у чанку 0. Окремо зазначу дрібницю з мого коду: куці хвости коротші за 10 слів я не індексую взагалі, бо вони й так покриті перекриттям попереднього вікна — без цього фільтра fixed-індекс засмічувався б векторами з трьох-чотирьох слів.

## Частина 5 — Гібридний пошук

`06_hybrid_search.py` будує локальний BM25-індекс (`rank_bm25.BM25Okapi`) по `title + abstract` усіх 10 000 статей — токенізація нижнім регістром по `\w+`, бо rank_bm25 сам жодного препроцесингу не робить, — і поєднує його з векторним пошуком по Pinecone через Reciprocal Rank Fusion: `score(d) = Σ 1/(k + rank)` по обох топ-10 списках, `k = 60`. Наприкінці скрипт окремо демонструє вплив параметра `k` (60 проти 1).

Вивід `06_hybrid_search.py`:

<details>
<summary>Повний вивід <code>outputs/06_hybrid_search.txt</code> (розгорнути)</summary>

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
======================================================================
=== Підготовка: модель, Pinecone, BM25 ===
Пристрій для моделі: mps
Підключено до індексу Pinecone: arxiv-papers
BM25-індекс побудовано, документів: 10000
======================================================================
=== Запит: "BERT fine-tuning" (точний термін) ===

--- Топ-5 BM25 (лексичний) ---
1. [BM25  18.691] Fine-Tuning BERT for Domain-Specific Question Answering: Toward Edu... (2025, cs.CL)
2. [BM25  17.025] You Only Compress Once: Towards Effective and Elastic BERT Compress... (2021, cs.CL)
3. [BM25  16.991] Exploiting Sentence-Level Representations for Passage Ranking (2021, cs.IR)
4. [BM25  15.635] LegalTurk Optimized BERT for Multi-Label Text Classification and NER (2024, cs.CL)
5. [BM25  13.704] Model Bias in NLP -- Application to Hate Speech Classification usin... (2021, cs.CL)

--- Топ-5 векторний (Pinecone, cosine) ---
1. [cos 0.8698] Alignment For Performance Improvement in Conversation Bots (2024, cs.LG)
2. [cos 0.8659] Diminishing Stereotype Bias in Image Generation Model using   Reinf... (2024, cs.CV)
3. [cos 0.8652] Uncovering RL Integration in SSL Loss: Objective-Specific Implicati... (2024, cs.LG)
4. [cos 0.8640] Maximising the Set-Piece Return: Optimising Football Corner Tactics... (2026, cs.LG)
5. [cos 0.8635] Mastering Strategy Card Game (Hearthstone) with Improved Techniques (2023, cs.LG)

--- Топ-5 гібридний (RRF) ---
1. [RRF 0.01639] [  BM25] Fine-Tuning BERT for Domain-Specific Question Answering: Toward Edu...
2. [RRF 0.01639] [вектор] Alignment For Performance Improvement in Conversation Bots
3. [RRF 0.01613] [  BM25] You Only Compress Once: Towards Effective and Elastic BERT Compress...
4. [RRF 0.01613] [вектор] Diminishing Stereotype Bias in Image Generation Model using   Reinf...
5. [RRF 0.01587] [  BM25] Exploiting Sentence-Level Representations for Passage Ranking
======================================================================
=== Запит: "Yann LeCun convolutional networks" (ім'я автора) ===

--- Топ-5 BM25 (лексичний) ---
1. [BM25  10.106] Cylindrical Convolutional Networks for Joint Object Detection and  ... (2020, cs.CV)
2. [BM25   9.516] Seeing Convolution Through the Eyes of Finite Transformation Semigr... (2019, cs.LG)
3. [BM25   8.614] Sparse Diffusion-Convolutional Neural Networks (2017, cs.LG)
4. [BM25   8.592] Graph Convolutional Neural Networks via Scattering (2018, cs.IT)
5. [BM25   8.579] Complex Network Classification with Convolutional Neural Network (2018, cs.CV)

--- Топ-5 векторний (Pinecone, cosine) ---
1. [cos 0.8919] KHNNs: hypercomplex neural networks computations via Keras using Te... (2024, cs.LG)
2. [cos 0.8795] Steps Toward Deep Kernel Methods from Infinite Neural Networks (2015, cs.LG)
3. [cos 0.8772] Convergence of Deep Neural Networks with General Activation Functio... (2022, cs.LG)
4. [cos 0.8746] TensorLayer: A Versatile Library for Efficient Deep Learning Develo... (2017, cs.LG)
5. [cos 0.8736] Graph Convolutional Neural Networks via Scattering (2018, cs.IT)

--- Топ-5 гібридний (RRF) ---
1. [RRF 0.03101] [обидва] Graph Convolutional Neural Networks via Scattering
2. [RRF 0.02878] [обидва] CNN-JEPA: Self-Supervised Pretraining Convolutional Neural Networks...
3. [RRF 0.01639] [  BM25] Cylindrical Convolutional Networks for Joint Object Detection and  ...
4. [RRF 0.01639] [вектор] KHNNs: hypercomplex neural networks computations via Keras using Te...
5. [RRF 0.01613] [  BM25] Seeing Convolution Through the Eyes of Finite Transformation Semigr...
======================================================================
=== Запит: "making computers understand human emotions from text" (перефразування без явних термінів) ===

--- Топ-5 BM25 (лексичний) ---
1. [BM25  23.219] A Systematic Study Of Various Fingertip Detection Techniques For Ai... (2023, cs.HC)
2. [BM25  17.017] Detection of Emotions in Hindi-English Code Mixed Text Data (2021, cs.CL)
3. [BM25  15.903] CPED: A Large-Scale Chinese Personalized and Emotional Dialogue Dat... (2022, cs.CL)
4. [BM25  15.540] Towards Empathetic Human-Robot Interactions (2016, cs.CL)
5. [BM25  15.363] AlignCap: Aligning Speech Emotion Captioning to Human Preferences (2024, cs.CL)

--- Топ-5 векторний (Pinecone, cosine) ---
1. [cos 0.8892] Understanding of Emotion Perception from Art (2021, cs.CV)
2. [cos 0.8884] Towards Empathetic Human-Robot Interactions (2016, cs.CL)
3. [cos 0.8855] Detection of Emotions in Hindi-English Code Mixed Text Data (2021, cs.CL)
4. [cos 0.8826] Feeds Don't Tell the Whole Story: Measuring Online-Offline Emotion ... (2026, cs.HC)
5. [cos 0.8795] Quantified Facial Temporal-Expressiveness Dynamics for Affect Analysis (2020, cs.CV)

--- Топ-5 гібридний (RRF) ---
1. [RRF 0.03200] [обидва] Detection of Emotions in Hindi-English Code Mixed Text Data
2. [RRF 0.03175] [обидва] Towards Empathetic Human-Robot Interactions
3. [RRF 0.03154] [обидва] Understanding of Emotion Perception from Art
4. [RRF 0.03055] [обидва] Feeds Don't Tell the Whole Story: Measuring Online-Offline Emotion ...
5. [RRF 0.01639] [  BM25] A Systematic Study Of Various Fingertip Detection Techniques For Ai...
======================================================================
=== Вплив параметра k у RRF ===

Запит: "BERT fine-tuning", топ-5 RRF поруч:

k=60                                                      | k=1
-------------------------------------------------------------------------------------------------------------------
Fine-Tuning BERT for Domain-Specific Question Answer...   | Fine-Tuning BERT for Domain-Specific Question Answer...
Alignment For Performance Improvement in Conversatio...   | Alignment For Performance Improvement in Conversatio...
You Only Compress Once: Towards Effective and Elasti...   | You Only Compress Once: Towards Effective and Elasti...
Diminishing Stereotype Bias in Image Generation Mode...   | Diminishing Stereotype Bias in Image Generation Mode...
Exploiting Sentence-Level Representations for Passag...   | Exploiting Sentence-Level Representations for Passag...

Спільних документів у топ-5: 5 із 5
Позицій з різними документами: 0 із 5
Порядок збігається повністю: так
======================================================================
Гібридний пошук завершено.
```

</details>

### Відповіді на теоретичні питання і порівняльна таблиця

Для гібридного пошуку я підняв локальний BM25-індекс (`rank_bm25`, BM25Okapi) по тих самих полях, що й вектори — title + abstract, — щоб порівняння методів було чесним, і зливав топ-10 кожного методу через Reciprocal Rank Fusion з k=60. Усі цифри нижче — з мого прогону `outputs/06_hybrid_search.txt`. Спершу зведена картина по трьох запитах:

| Запит | Топ-1 BM25 | Топ-1 векторний | Топ-1 гібридний (RRF) |
|---|---|---|---|
| "BERT fine-tuning" | Fine-Tuning BERT for Domain-Specific Question Answering | Alignment For Performance Improvement in Conversation Bots | Fine-Tuning BERT for Domain-Specific QA (прийшов з BM25) |
| "Yann LeCun convolutional networks" | Cylindrical Convolutional Networks for Joint Object Detection | KHNNs: hypercomplex neural networks via Keras | Graph Convolutional Neural Networks via Scattering (обидва списки) |
| "making computers understand human emotions from text" | A Systematic Study Of Various Fingertip Detection Techniques | Understanding of Emotion Perception from Art | Detection of Emotions in Hindi-English Code Mixed Text (обидва списки) |

У двох запитах із трьох гібридний топ-1 — це документ-консенсус, який жоден метод окремо не поставив на перше місце. Це і є головна властивість RRF: він не вибирає переможця між методами, а винагороджує згоду між ними, і саме такі "узгоджені" статті в моєму прогоні виявилися найрелевантнішими.

#### 1. Який метод дав кращий результат і чому

Єдиного переможця немає — все залежить від типу запиту, і мій прогін це показав дуже наочно. На запиті "BERT fine-tuning" впевнено виграв BM25: його топ-1 "Fine-Tuning BERT for Domain-Specific Question Answering" (оцінка 18.691) — точне влучання, і вся лексична п'ятірка містить BERT у назві. Векторний пошук натомість видав загальні статті про донавчання й alignment без жодної згадки BERT — бота для розмов, RL проти стереотипів у генерації зображень, і навіть статті про Hearthstone та кутові у футболі. Показово, що cosine-оцінки при цьому стиснуті у вузький діапазон 0.8635–0.8698: модель не знайшла виразного семантичного сусідства і повернула "щось про тюнінг моделей взагалі". Для рідкісного точного терміна лексика б'є семантику.

Запит "Yann LeCun convolutional networks" не виграв ніхто, і це найкорисніший негативний результат прогону. Обидва методи повернули статті про згорткові мережі, повністю проігнорувавши ім'я. Причина прозаїчна, і я перевірив її по скрипту: корпус для BM25 — це `title + abstract`, поле authors у текст не входить, тож токени "yann" і "lecun" шукалися лексично по абстрактах і не знайшлися в жодному з 10 000 документів (робіт самого LeCun у моєму семплі, схоже, просто немає, а колеги не згадують його на ім'я в анотаціях). Висновок для себе: пошук за автором — це не задача повнотекстового пошуку по абстрактах, а задача фільтрації по метаданих, і жоден із трьох методів у такій постановці її не вирішує.

На перефразованому запиті "making computers understand human emotions from text" виграв векторний пошук: "Understanding of Emotion Perception from Art" (cos 0.8892) і "Towards Empathetic Human-Robot Interactions" семантично точно в темі, хоча спільних ключових слів із запитом майже немає. BM25 тут провалився показово: його топ-1 — "A Systematic Study Of Various Fingertip Detection Techniques" з оцінкою аж 23.219 (найвищою за весь прогін!), стаття про розпізнавання кінчиків пальців, що набрала бал на збігах частотних слів запиту на кшталт "human" і "understand". Класична пастка лексичного пошуку: багато токенів збіглося, а сенс — ні. Разом ці три випадки й пояснюють, навіщо гібрид: методи компенсують слабкості один одного.

#### 2. Чи з'явилися в гібридному топ-5 документи, яких не було в топ-5 окремих методів

Так, і в строгому сенсі теж. У запиті про LeCun стаття "CNN-JEPA: Self-Supervised Pretraining Convolutional Neural Networks" стоїть на #2 гібрида з позначкою "обидва", хоча її немає ні в топ-5 BM25, ні в топ-5 вектора. З її RRF-балу 0.02878 позиції відновлюються однозначно: 1/69 + 1/70, тобто #9 в одному списку і #10 в іншому — самий хвіст обох топ-10. І цей "хвостовий" документ обігнав одноосібних лідерів кожного списку, які при k=60 отримують лише 1/61 ≈ 0.01639. У цьому вся механіка RRF: два середні-слабкі ранги в сумі дають більше, ніж один перший.

М'якша версія того самого ефекту — у запиті про емоції. "Feeds Don't Tell the Whole Story" був #4 у вектора і лише #7 у BM25 (поза друкованим топ-5; це видно з балу 0.03055 = 1/64 + 1/67), але в гібриді піднявся на #4 уже як консенсусний. Аналогічно "Understanding of Emotion Perception from Art": #1 вектора, #6 BM25 — і #3 гібрида з балом 0.03154 = 1/61 + 1/66. Тобто RRF систематично витягує нагору документи середніх позицій обох списків повз статті, які подобаються лише одному методу.

#### 3. Як зміна k у RRF впливає на видачу (k=60 проти k=1)

У моєму прогоні для "BERT fine-tuning" топ-5 при k=60 і k=1 виявилися ідентичними: 5 із 5 спільних документів, нуль позицій з розбіжностями, порядок збігається повністю. Спочатку це здивувало, але пояснення просте і видно його прямо у видачі: гібридний топ цього запиту складається лише з позначок [BM25] та [вектор] — списки не перетинаються. Для неперетинних списків RRF-бал документа — це один-єдиний доданок 1/(k + rank), а ця функція монотонно спадає по рангу при будь-якому k, тож підсумковий порядок — просто чергування двох списків за рангами: 1/(k+1) > 1/(k+2) > ... незалежно від того, k=1 чи k=60. Документи з однаковим рангом у різних списках отримують рівні бали, і їхній взаємний порядок фіксується стабільністю сортування — теж однаково для обох k.

Параметр k починає реально працювати тоді, коли документ присутній в обох списках на різних позиціях. Найкращий приклад — "Graph Convolutional Neural Networks via Scattering" із запиту про LeCun: #4 у BM25 і #5 у вектора. При k=60 його бал 1/64 + 1/65 ≈ 0.03101 — майже вдвічі вищий за бал будь-якого одноосібного лідера (1/61 ≈ 0.01639), тому він очолив гібрид. Я перерахував той самий випадок вручну для k=1 — і картина перевертається: документ отримав би 1/5 + 1/6 ≈ 0.367, тоді як лідери окремих списків мають по 1/2 = 0.5, тож "Cylindrical Convolutional Networks" і "KHNNs" вискочили б над ним, а консенсусна стаття впала б з #1 на #3. Механіка в тому, що малий k робить розриви між сусідніми рангами величезними (1/2 проти 1/3 — це 50% різниці), а великий майже стирає їх (1/61 проти 1/62 — лише 1.6%): тому великий k преміює присутність в обох списках, а малий — лідерство хоча б в одному. Дефолтний k=60 — це свідомий вибір на користь консенсусу, і на моїх даних він себе виправдав.

## Частина 6 — Аналіз і висновки

#### 1. Коли семантичний пошук кращий за keyword-based, і навпаки

Найкраще це видно на трьох запитах з мого гібридного експерименту (`outputs/06_hybrid_search.txt`). На запиті **"BERT fine-tuning"** BM25 розгромив вектори: перше ж місце — "Fine-Tuning BERT for Domain-Specific Question Answering" зі скором 18.69, далі ще три BERT-статті. Векторний пошук на тому ж запиті повернув щось про conversation-ботів, Hearthstone і футбольні кутові з cosine близько 0.86 — для specter2 короткий запит з двох термінів виявився занадто бідним на семантику, і модель "розмазала" його по всьому ML-простору. Зворотна картина на запиті **"making computers understand human emotions from text"**: тут жодного точного терміна немає, і BM25 на першому місці видав статтю про fingertip detection (скор 23.2 — чистий збіг частотних слів на кшталт "human"), тоді як вектори впевнено принесли "Understanding of Emotion Perception from Art" (0.8892) і "Towards Empathetic Human-Robot Interactions" (0.8884), тобто саме emotion/affect-тематику. А мій улюблений приклад — **"teaching machines to recognize objects in pictures"**: семантичний пошук поставив на перше місце "Visual Character Recognition using Artificial Neural Networks" (0.8601), хоча запит і назва не мають жодного спільного ключового слова — recognize/recognition навіть морфологічно не збіглися б у наївному лексичному пошуку, а "pictures" ніде в анотації не фігурує.

З цього я для себе сформулював правило: якщо користувач знає точний термін, абревіатуру, ім'я або ідентифікатор (BERT, RRF, номер CVE, назва методу) — лексичний пошук точніший і дешевший; якщо користувач описує потребу "своїми словами", перефразовує або шукає синонімами — виграє семантика. У продакшні я б не обирав, а брав гібрид: у моєму прогоні RRF на запиті "Yann LeCun convolutional networks" підняв нагору документи, які знайшли обидва методи ("Graph Convolutional Neural Networks via Scattering", RRF 0.0310), і це найнадійніший сигнал релевантності з усіх, що я бачив у цій роботі.

#### 2. Як розмір чанка впливає на якість пошуку

У моєму експерименті (частина 4) я різав 30 найдовших анотацій (294–482 слова) вікном у 80 слів з перекриттям 20 — вийшло 156 fixed-чанків із середньою довжиною 75.7 слова проти 148 semantic-чанків по 62.8 слова. Якби я взяв чанк у 10–15 слів, кожен фрагмент перетворився б на обірваний шматок речення без контексту: ембединг такого уривка шумний, бо mean pooling усереднює по жменьці токенів, серед яких половина — службові слова. Плюс суто інженерний бік: кількість векторів зросла б приблизно вп'ятеро-вшестеро (з моїх 156 до ~800–900 лише на 30 анотаціях), а це прямі витрати на storage і write units у Pinecone, повільніший upsert і дублікати одного документа по всьому топ-K. Протилежна крайність, 500+ слів на чанк, б'є в ліміт контексту specter2 — 512 токенів: sentence-transformers мовчки відріже хвіст, і все, що після ~350–400 слів, просто не потрапить в ембединг, а те, що потрапило, стане "усередненою кашею" з кількох тем — вектор перестає відповідати будь-якій з них окремо. Мої 80 слів гарантовано вміщуються в контекст і зазвичай тримають одну думку, хоча приклад із paper_5476 показав слабкість fixed-стратегії: вікно розрізало речення посередині ("...The model integrates | interdisciplinary approach simulating..."), чого semantic-нарізка по межах речень не допускає — і в порівняльному пошуку semantic-чанки давали трохи охайніші фрагменти при тих самих топових документах.

Чи є універсальний оптимум — на мою думку, ні, він залежить від задачі. Для QA по конкретних фактах кращі коротші чанки (точніше влучання у фрагмент з відповіддю), для оглядового пошуку документів — довші (більше контексту на вектор, менше дублікатів). Для моїх arXiv-анотацій діапазон 60–100 слів виглядає розумним компромісом: обидва мої індекси в цьому діапазоні дали практично однакові топ-5 на обох тестових запитах, тобто якість пошуку тут вже не деградує, а вартість індексації мінімальна.

#### 3. Що було б, якби метрика індексу не відповідала моделі

Це той випадок, де інтуїція каже "все зламається", а математика — "майже нічого". Припустимо, я створив би індекс з `metric="euclidean"`, а модель, як і зараз, повертає нормалізовані вектори (`normalize_embeddings=True`). Для одиничних векторів ||a−b||² = ||a||² + ||b||² − 2(a·b) = 2 − 2cos(a,b), тобто квадрат L2-відстані — це монотонно спадна функція косинуса: чим більший косинус, тим менша відстань. Ранжування ідентичне, топ-K не зміниться ні на один документ. Я перевірив це не лише на папері: у частині 3 я порахував усі три метрики локально по всіх 10 000 векторах, і топ-5 збігся аж до порядку, а числа зійшлися з формулою — для топ-1 cos=0.8601 маємо sqrt(2 − 2·0.8601) = 0.529, що точнісінько дорівнює L2=0.5290 з мого виводу. Зламалася б лише інтерпретація скорів: Pinecone для euclidean повертає значення "чим менше, тим краще", і код, який звично сортує за спаданням score або відсікає результати порогом на кшталт `score > 0.8`, почав би тихо повертати найгірші збіги замість найкращих. Висновок: з нормалізованими векторами cosine, dot product і L2 взаємозамінні за порядком результатів, але узгодженість метрики з моделлю все одно критична — не для ранжування, а для порогів, відсічок і взагалі будь-якої логіки, що читає абсолютні значення скорів. Тому я обрав cosine: її значення хоч якось інтерпретуються людиною.

#### 4. Обмеження безкоштовного тарифу Pinecone і масштабування до 10 млн документів

Зі Starter-планом я зіткнувся впритул. По-перше, регіон — лише aws/us-east-1: із Європи кожен query їде через Атлантику, для батчових скриптів це непомітно, але в інтерактивному застосунку додаткові ~100 мс латентності на кожен запит вже відчутні. По-друге, ліміт у 5 serverless-індексів — у мене їх уже 3 (arxiv-papers плюс arxiv-chunks-fixed і arxiv-chunks-semantic з експерименту з чанкінгом), тобто ще один-два експерименти, і довелося б щось видаляти або переїжджати на namespaces. По-третє, квоти 2 GB сховища, 2M write units і 1M read units на місяць — мої 10 000 векторів по 768 float32 займають близько 30 МБ і в ці рамки влазять з величезним запасом, але саме через ліміт метаданих у 40 КБ на вектор я різав abstract до 500 символів у метаданих (константа `ABSTRACT_MAX_CHARS = 500` у `03_load_to_pinecone.py`) — повний текст у метаданих зберігати і не варто, і небезпечно за квотою.

Для 10 млн статей замість 10 тисяч арифметика змінюється принципово: 10M × 768 × 4 байти ≈ 30 ГБ самих лише векторів — Starter з його 2 ГБ не вміщає це навіть теоретично, тож перший крок — платний serverless. Далі я б шардував колекцію по namespaces (наприклад, за категорією або роком — мої ж експерименти з фільтрами показали, що фільтр за роком повністю змінює видачу, тож такий поділ ще й природний для запитів), заливав би дані паралельними batch-upsert'ами — мій послідовний upsert 10к векторів пачками по 200 зайняв ~49 секунд, тож на 10M він масштабується в години, а не хвилини. Метадані тримав би мінімальними (id, рік, категорія), а повні тексти та анотації — в окремому сховищі типу S3 або Postgres, підтягуючи їх по id вже після пошуку. Якщо 30 ГБ векторів тиснуть на бюджет — квантизація (PQ) або зменшення розмірності, наприклад Matryoshka-ембединги, які дозволяють різати 768 вимірів до 256 з невеликою втратою якості. А якщо хочеться зовсім піти від vendor lock-in і помісячних квот — self-hosted Qdrant на власному сервері: 30 ГБ векторів з HNSW цілком підйомні для однієї машини з 64 ГБ RAM, і саме це я б спробував першим для некомерційного проєкту такого масштабу.

## Підсумок

Найцінніше з цієї роботи для мене — не сам Pinecone (API в нього навмисно простий), а три спостереження з експериментів. Перше: нормалізація ембеддингів — це не галочка в параметрах, а рішення, яке робить cosine, dot і L2 взаємозамінними і рятує від цілого класу помилок неузгодженості між моделлю та індексом; я перевірив тотожність `||a−b||² = 2−2cos` на власних числах, і вона зійшлася до четвертого знака. Друге: жоден метод пошуку не виграє всюди — BM25 розгромив вектори на точному терміні, вектори розгромили BM25 на перефразуванні, а найстабільніші результати дав RRF, який навіть не дивиться на скори, лише на ранги. Третє, найнеочікуваніше: найбільший вплив на якість усього пайплайна мала не модель і не база, а вибірка даних — «перші 10 000 рядків» з методички дали б корпус фізики 2007 року, на якому половина завдання не має сенсу; довелося це помітити, перевірити і чесно перевибрати дані. Окремий практичний висновок про chunking: fixed-вікна дешеві й передбачувані, але ріжуть речення посередині, і такі обірвані чанки реально спливали в моїх топ-5 — semantic-нарізка по межах речень дала охайніші сніпети за ту саму кількість векторів.
