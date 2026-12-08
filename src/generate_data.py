import json
import random
import re
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
OUTPUT_DIR = Path("data/synthetic")

# 8 классов из схемы (Раздел 2 методички)
ENTITY_CLASSES = [
    "имя",
    "ДАТА",
    "ТЕЛЕФОН",
    "ПОЧТА",
    "ИДЕНТИФИКАТОР",
    "МЕСТО",
    "ОРГАНИЗАЦИЯ",
    "ВОЗРАСТ",
]

# Словари синтетических значений (включая инициалы, дефисы, склонения, разные форматы)
POOLS = {
    "имя": [
        "Иванов Иван Иванович",
        "Петрова А. С.",
        "Смирнов-Волков Д.А.",
        "Кузнецовой Елены Павловны",
        "Соколову М. В.",
        "О'Коннор Анна",
        "аль-Мансур Тимур",
    ],
    "ДАТА": [
        "12.03.2026",
        "04/11/2025",
        "15 января 2026 г.",
        "2026-02-28",
        "9 мая 2024",
    ],
    "ТЕЛЕФОН": [
        "+7 900 123-45-67",
        "8 (8142) 55-44-33",
        "+79210001122",
        "8-911-222-33-44",
    ],
    "ПОЧТА": [
        "patient.test@example.org",
        "ivanov_87@med-mail.ru",
        "clinic.doc+1@petrsu-edu.ru",
    ],
    "ИДЕНТИФИКАТОР": [
        "полис 1234 567890",
        "СНИЛС 112-233-445 95",
        "карта № АБ-40921",
        "ЕНП 9876543210123456",
    ],
    "МЕСТО": [
        "г. Петрозаводск",
        "Республика Карелия, г. Кондопога",
        "ул. Ленина, д. 15, кв. 42",
        "пос. Шуя",
    ],
    "ОРГАНИЗАЦИЯ": [
        "ГБУЗ «Учебная больница»",
        "ООО «МедЦентр Плюс»",
        "Городская поликлиника № 2",
        "ФГБОУ ВО ПетрГУ",
    ],
    "ВОЗРАСТ": [
        "87 лет",
        "42 года",
        "31 год",
        "65-летний",
        "возраст 19 лет",
    ],
}

# Шаблоны с персональными данными (включая переносы строк \n и неоднозначные числа)
POSITIVE_TEMPLATES = [
    ("T01", "Пациент {имя}, возраст: {ВОЗРАСТ}, поступил {ДАТА} в {ОРГАНИЗАЦИЯ}."),
    ("T02", "Выписка оформлена на имя: {имя} ({ВОЗРАСТ}).\nАдрес проживания: {МЕСТО}."),
    ("T03", "Контактные данные: тел. {ТЕЛЕФОН}, e-mail {ПОЧТА}.\nИдентификатор: {ИДЕНТИФИКАТОР}."),
    ("T04", "{ДАТА} проведена консультация в {ОРГАНИЗАЦИЯ} ({МЕСТО}). Пациент {имя}, {ИДЕНТИФИКАТОР}."),
    ("T05", "Для связи с пациентом {имя} ({ВОЗРАСТ}) использовать {ТЕЛЕФОН} или {ПОЧТА}."),
    ("T06", "Направление от {ДАТА}: {ОРГАНИЗАЦИЯ}, {МЕСТО}.\nДокумент: {ИДЕНТИФИКАТОР}, тел. {ТЕЛЕФОН}."),
    ("T07", "Повторный приём {ДАТА}, пациент {имя}, {ВОЗРАСТ}, предъявлен {ИДЕНТИФИКАТОР}, почта {ПОЧТА}."),
    ("T08", "Осмотр на дому по адресу {МЕСТО} ({ДАТА}). Больной {имя}, {ВОЗРАСТ}, связь: {ТЕЛЕФОН}."),
    ("T09", "В {ОРГАНИЗАЦИЯ} зарегистрирован {ИДЕНТИФИКАТОР} на {имя}. Почта: {ПОЧТА}."),
    ("T10", "Перенос записи на {ДАТА} в {ОРГАНИЗАЦИЯ} ({МЕСТО}), тел. {ТЕЛЕФОН}, {ВОЗРАСТ}. АД 120/80."),
]

# Отрицательные шаблоны (без персональных сведений, но с числами и медтерминами)
NEGATIVE_TEMPLATES = [
    ("N01", "Артериальное давление 120/80 мм рт. ст., пульс 72 уд/мин, температура 36.6."),
    ("N02", "Назначен амоксициллин 500 мг 2 раза в сутки курсом на 7 дней."),
    ("N03", "Показатели крови: гемоглобин 135 г/л, лейкоциты 6.4, СОЭ 12 мм/ч."),
    ("N04", "Рекомендована контрольная флюорография через 6 месяцев и диета № 5."),
    ("N05", "Жалобы на периодические боли в поясничном отделе позвоночника при нагрузке."),
    ("N06", "ЭКГ без острой очаговой патологии, ритм синусовый, ЧСС 68 в минуту."),
]

TOKEN_PATTERN = re.compile(r"[А-ЯЁа-яёA-Za-z0-9]+(?:[-_@.+][А-ЯЁа-яёA-Za-z0-9]+)*|[^\w\s]")


def tokenize_with_spans(text: str) -> list[dict]:
    """Разбивает текст на слова/знаки препинания с сохранением символьных позиций."""
    return [
        {"text": m.group(0), "start": m.start(), "end": m.end()}
        for m in TOKEN_PATTERN.finditer(text)
    ]


def convert_to_bio(tokens: list[dict], entities: list[dict]) -> list[str]:
    """Переводит символьные диапазоны сущностей в последовательность BIO-меток по словам."""
    bio_tags = ["O"] * len(tokens)
    for ent in entities:
        started = False
        for idx, tok in enumerate(tokens):
            if tok["start"] >= ent["start"] and tok["end"] <= ent["end"]:
                if not started:
                    bio_tags[idx] = f"B-{ent['label']}"
                    started = True
                else:
                    bio_tags[idx] = f"I-{ent['label']}"
    return bio_tags


def render_record(rng: random.Random, group_id: str, template: str, idx: int) -> dict:
    text_parts = []
    entities = []
    cursor = 0
    last_end = 0

    for match in re.finditer(r"\{([А-ЯЁа-яё]+)\}", template):
        prefix = template[last_end : match.start()]
        text_parts.append(prefix)
        cursor += len(prefix)

        label = match.group(1)
        value = rng.choice(POOLS[label])
        start = cursor
        end = start + len(value)
        entities.append({"start": start, "end": end, "label": label, "text": value})

        text_parts.append(value)
        cursor = end
        last_end = match.end()

    text_parts.append(template[last_end:])
    full_text = "".join(text_parts)

    token_spans = tokenize_with_spans(full_text)
    tokens = [t["text"] for t in token_spans]
    bio_tags = convert_to_bio(token_spans, entities)

    return {
        "id": f"rec_{idx:04d}",
        "group_id": group_id,
        "text": full_text,
        "entities": entities,
        "tokens": tokens,
        "token_spans": token_spans,
        "bio_tags": bio_tags,
    }


def validate_records(records: list[dict]) -> None:
    """Автоматическая проверка границ, пересечений и требований к объёму корпуса."""
    counts = {cls: 0 for cls in ENTITY_CLASSES}
    neg_count = 0

    for rec in records:
        text = rec["text"]
        ents = sorted(rec["entities"], key=lambda x: x["start"])
        token_starts = {t["start"] for t in rec["token_spans"]}
        token_ends = {t["end"] for t in rec["token_spans"]}

        if not ents:
            neg_count += 1

        prev_end = -1
        for ent in ents:
            s, e, lbl = ent["start"], ent["end"], ent["label"]
            assert 0 <= s < e <= len(text), f"Выход за границы текста в {rec['id']}"
            assert s >= prev_end, f"Пересечение сущностей в {rec['id']}"
            assert text[s:e] == ent["text"], f"Несовпадение подстроки в {rec['id']}"
            assert s in token_starts and e in token_ends, f"Граница сущности не совпала с токеном в {rec['id']}"
            counts[lbl] += 1
            prev_end = e

        assert len(rec["tokens"]) == len(rec["bio_tags"]), f"Разная длина токенов и меток в {rec['id']}"

    assert len(records) >= 120, f"Мало записей: {len(records)} (нужно >= 120)"
    assert neg_count >= 30, f"Мало отрицательных записей: {neg_count} (нужно >= 30)"
    for cls, cnt in counts.items():
        assert cnt >= 25, f"Мало примеров класса {cls}: {cnt} (нужно >= 25)"

    print("Проверка корпуса пройдена успешно!")
    print(f"Всего записей: {len(records)} | Отрицательных: {neg_count}")
    print(f"Количество сущностей по классам: {counts}")


def main() -> None:
    rng = random.Random(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    idx = 0

    # 110 позитивных записей (по 11 на каждый из 10 шаблонов)
    for tpl_id, tpl in POSITIVE_TEMPLATES:
        for _ in range(11):
            records.append(render_record(rng, tpl_id, tpl, idx))
            idx += 1

    # 36 отрицательных записей (по 6 на каждый из 6 шаблонов)
    for tpl_id, tpl in NEGATIVE_TEMPLATES:
        for _ in range(6):
            records.append(render_record(rng, tpl_id, tpl, idx))
            idx += 1

    validate_records(records)

    # Сохраняем seed и шаблоны для воспроизводимости
    metadata = {
        "seed": SEED,
        "entity_classes": ENTITY_CLASSES,
        "positive_templates": dict(POSITIVE_TEMPLATES),
        "negative_templates": dict(NEGATIVE_TEMPLATES),
    }
    with (OUTPUT_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # Разбиение на train / val / test строго по группам (group_id)
    groups = [r["group_id"] for r in records]
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_val_idx, test_idx = next(gss_test.split(records, groups=groups))

    train_val = [records[i] for i in train_val_idx]
    test = [records[i] for i in test_idx]

    tv_groups = [r["group_id"] for r in train_val]
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, val_idx = next(gss_val.split(train_val, groups=tv_groups))

    splits = {
        "train": [train_val[i] for i in train_idx],
        "val": [train_val[i] for i in val_idx],
        "test": test,
    }

    for split_name, items in splits.items():
        out_path = OUTPUT_DIR / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Сохранено {split_name}: {len(items)} записей -> {out_path}")


if __name__ == "__main__":
    main()