import json
from pathlib import Path


def merge_overlapping_spans(entities: list[dict]) -> list[dict]:
    """
    Объединяет пересекающиеся или вложенные диапазоны сущностей.
    Если пересекаются разные типы (например, regex и модель), ставит метку [ПДН_СМЕШАННОЕ].
    """
    if not entities:
        return []

    sorted_ents = sorted(entities, key=lambda x: (x["start"], -x["end"]))
    merged = [dict(sorted_ents[0])]

    for current in sorted_ents[1:]:
        prev = merged[-1]
        if current["start"] < prev["end"]:
            # Есть перекрытие диапазонов
            prev["end"] = max(prev["end"], current["end"])
            if prev["label"] != current["label"]:
                prev["label"] = "ПДН_СМЕШАННОЕ"
        else:
            merged.append(dict(current))

    return merged


def mask_text(text: str, entities: list[dict]) -> str:
    """
    Безопасно заменяет сущности на маркеры [КЛАСС] справа налево,
    сохраняя валидность символьных позиций левее по тексту.
    """
    clean_entities = merge_overlapping_spans(entities)

    # Сортируем строго справа налево (по убыванию start)
    for ent in sorted(clean_entities, key=lambda x: x["start"], reverse=True):
        s, e, label = ent["start"], ent["end"], ent["label"]
        if not (0 <= s <= e <= len(text)):
            raise ValueError(f"Некорректные границы сущности: ({s}, {e}) для текста длины {len(text)}")
        marker = f"[{label}]"
        text = text[:s] + marker + text[e:]

    return text


def main() -> None:
    preds_path = Path("reports/rubert_finetuned_preds.json")
    records = json.loads(preds_path.read_text(encoding="utf-8"))

    masked_examples = []
    for rec in records[:10]:
        masked_examples.append(
            {
                "id": rec["id"],
                "original_synthetic": rec["text"],
                "masked_text": mask_text(rec["text"], rec["pred_entities"]),
                "applied_entities": rec["pred_entities"],
            }
        )

    out_path = Path("reports/masked_examples.json")
    out_path.write_text(json.dumps(masked_examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Примеры до и после маскирования сохранены в {out_path}\n")
    for item in masked_examples[:3]:
        print("ДО:   ", item["original_synthetic"])
        print("ПОСЛЕ:", item["masked_text"])
        print("-" * 50)


if __name__ == "__main__":
    main()