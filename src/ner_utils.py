from src.generate_data import ENTITY_CLASSES

# Формируем полный список BIO-меток (17 штук: O + по 2 на каждый из 8 классов)
LABEL_LIST = ["O"] + [
    f"{prefix}-{cls}" for cls in ENTITY_CLASSES for prefix in ("B", "I")
]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}


def align_labels(word_labels: list[str], word_ids: list[int | None]) -> list[int]:
    """
    Согласует BIO-метки слов с подтокенами BERT (Раздел 5.1 методички).
    Стратегия для последующих подтокенов слова: согласованная I-метка.
    """
    result = []
    previous_word_id = None

    for word_id in word_ids:
        if word_id is None:
            # Спецтокены [CLS], [SEP], [PAD]
            result.append(-100)
        elif word_id != previous_word_id:
            # Первый подтокен нового слова
            label = word_labels[word_id]
            result.append(LABEL2ID[label])
        else:
            # Последующие подтокены того же слова: B-X -> I-X
            label = word_labels[word_id]
            aligned_label = "I-" + label[2:] if label.startswith("B-") else label
            result.append(LABEL2ID[aligned_label])
        previous_word_id = word_id

    return result


def decode_predictions_to_spans(
    pred_ids: list[int],
    word_ids: list[int | None],
    token_spans: list[dict],
) -> list[dict]:
    """
    Восстанавливает сущности с символьными границами (start, end, label)
    из предсказанных ID меток подтокенов (Раздел 5.1, пункт 5).
    """
    # Берём предсказание по первому подтокену каждого слова
    word_preds = {}
    for pred_id, word_id in zip(pred_ids, word_ids):
        if word_id is not None and word_id not in word_preds:
            word_preds[word_id] = ID2LABEL[pred_id]

    entities = []
    current_ent = None

    for word_idx, span in enumerate(token_spans):
        tag = word_preds.get(word_idx, "O")

        if tag.startswith("B-"):
            if current_ent is not None:
                entities.append(current_ent)
            current_ent = {
                "start": span["start"],
                "end": span["end"],
                "label": tag[2:],
            }
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            if current_ent is not None and current_ent["label"] == ent_type:
                # Продолжаем текущую сущность
                current_ent["end"] = span["end"]
            else:
                # Если модель выдала I- без B-, начинаем новую сущность
                if current_ent is not None:
                    entities.append(current_ent)
                current_ent = {
                    "start": span["start"],
                    "end": span["end"],
                    "label": ent_type,
                }
        else:
            if current_ent is not None:
                entities.append(current_ent)
                current_ent = None

    if current_ent is not None:
        entities.append(current_ent)

    return entities