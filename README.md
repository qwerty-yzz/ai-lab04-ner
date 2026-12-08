# Лабораторная работа № 4: Обезличивание медицинских данных (NER)

Учебный конвейер для распознавания и безопасного маскирования персональных данных в синтетических медицинских записях на базе **RuBERT** (`DeepPavlov/rubert-base-cased`), регулярных выражений и базовой модели **SciBERT**.

## Структура репозитория
- `configs/` — зафиксированные гиперпараметры экспериментов (`scibert.json`, `rubert.json`).
- `data/synthetic/` — синтетический корпус (`train.jsonl`, `val.jsonl`, `test.jsonl`) и метаданные генерации (`metadata.json`).
- `src/generate_data.py` — генератор синтетического корпуса, конвертер в BIO и валидатор границ.
- `src/baselines.py` — базовый слой регулярных выражений (E0) и расчёт метрик.
- `src/ner_utils.py` — согласование BIO-меток с подтокенами (`word_ids`) и декодирование символьных диапазонов.
- `src/train_and_eval.py` — единый скрипт обучения, выбора чекпоинта на валидации и оценки на тесте.
- `src/evaluate.py` — расчёт 95% доверительного интервала (bootstrap), матрицы путаницы и выгрузка ошибок.
- `src/masking.py` — безопасное маскирование сущностей справа налево с обработкой перекрытий.
- `tests/test_pipeline.py` — модульные тесты (`pytest`).
- `docs/` — паспорт данных (`data_card.md`), паспорт модели (`model_card.md`), паспорт угроз (`threat_model.md`).
- `reports/lab04-report.md` — итоговый отчёт с таблицами метрик и галереей 12 ошибок.

## Быстрый запуск (Ubuntu / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets seqeval scikit-learn pandas numpy pytest accelerate

# 1. Генерация и проверка синтетического корпуса
python src/generate_data.py

# 2. Базовые регулярные выражения (E0)
python src/baselines.py

# 3. Базовая модель SciBERT (E0) и дообучение RuBERT (E1)
python -m src.train_and_eval --config configs/scibert.json
CUDA_VISIBLE_DEVICES="" python -m src.train_and_eval --config configs/rubert.json

# 4. Углублённая оценка, маскирование и модульные тесты
python src/evaluate.py
python src/masking.py
python -m pytest -v
