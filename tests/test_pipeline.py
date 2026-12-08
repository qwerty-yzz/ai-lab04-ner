import random
from transformers import AutoTokenizer

from src.baselines import evaluate_entities
from src.generate_data import POSITIVE_TEMPLATES, render_record
from src.masking import mask_text, merge_overlapping_spans
from src.ner_utils import align_labels, decode_predictions_to_spans


def test_spans_restore_exact_substring():
    """1. Символьные позиции точно восстанавливают исходную подстроку."""
    rng = random.Random(42)
    rec = render_record(rng, "T01", POSITIVE_TEMPLATES[0][1], 0)
    for ent in rec["entities"]:
        assert rec["text"][ent["start"] : ent["end"]] == ent["text"]


def test_spans_bounds_and_no_overlaps():
    """2. Диапазоны сущностей не выходят за границы и не пересекаются после слияния."""
    text = "Пациент Иванов Иван, тел. +7 900 123-45-67."
    raw_entities = [
        {"start": 8, "end": 19, "label": "имя"},
        {"start": 26, "end": 42, "label": "ТЕЛЕФОН"},
        {"start": 26, "end": 35, "label": "ИДЕНТИФИКАТОР"},  # искусственное перекрытие
    ]
    merged = merge_overlapping_spans(raw_entities)
    prev_end = -1
    for ent in merged:
        assert 0 <= ent["start"] < ent["end"] <= len(text)
        assert ent["start"] >= prev_end
        prev_end = ent["end"]


def test_labels_length_and_special_tokens():
    """3 и 4. Число меток совпадает с числом токенов, а спецтокены и PAD равны -100."""
    tokenizer = AutoTokenizer.from_pretrained("DeepPavlov/rubert-base-cased")
    tokens = ["Пациент", "Иванов", "поступил", "в", "Петрозаводск"]
    bio_tags = ["O", "B-имя", "O", "O", "B-МЕСТО"]

    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        max_length=16,
        padding="max_length",
        truncation=True,
    )
    word_ids = enc.word_ids()
    aligned = align_labels(bio_tags, word_ids)

    # Длина меток == длине input_ids
    assert len(aligned) == len(enc["input_ids"])

    # Все спецтокены ([CLS], [SEP], [PAD]), где word_id is None, имеют метку -100
    for w_id, label_id in zip(word_ids, aligned):
        if w_id is None:
            assert label_id == -100
        else:
            assert label_id != -100


def test_metric_evaluator_manual_tp_fp_fn():
    """5. Вычислитель метрик правильно считает вручную заданный пример TP, FP и FN."""
    # Эталон: 1 почта (найдётся -> TP=1), 1 полис (найдётся -> TP=1), 1 СНИЛС (пропустится -> FN=1)
    # Плюс в тексте есть лишний набор цифр, который регулярка примет за телефон (FP=1)
    records = [
        {
            "text": "Почта test@example.org, полис 1234 567890, СНИЛС 112-233-445 95, код 89001112233.",
            "entities": [
                {"start": 6, "end": 22, "label": "ПОЧТА"},
                {"start": 24, "end": 41, "label": "ИДЕНТИФИКАТОР"},
                {"start": 43, "end": 63, "label": "ИДЕНТИФИКАТОР"},
            ],
        }
    ]
    res = evaluate_entities(records, ["ПОЧТА", "ТЕЛЕФОН", "ИДЕНТИФИКАТОР"])

    assert res["ПОЧТА"]["TP"] == 1 and res["ПОЧТА"]["FP"] == 0 and res["ПОЧТА"]["FN (пропуски)"] == 0
    assert res["ТЕЛЕФОН"]["TP"] == 0 and res["ТЕЛЕФОН"]["FP"] == 1 and res["ТЕЛЕФОН"]["FN (пропуски)"] == 0
    assert (
        res["ИДЕНТИФИКАТОР"]["TP"] == 1
        and res["ИДЕНТИФИКАТОР"]["FP"] == 0
        and res["ИДЕНТИФИКАТОР"]["FN (пропуски)"] == 1
    )


def test_masking_removes_pii_and_preserves_rest():
    """6. Маскирование не оставляет исходный идентификатор и сохраняет остальной текст."""
    text = "Врач принял пациента Иванов Иван (полис 1234 567890) в кабинете № 4."
    entities = [
        {"start": 21, "end": 32, "label": "имя"},
        {"start": 34, "end": 51, "label": "ИДЕНТИФИКАТОР"},
    ]
    masked = mask_text(text, entities)

    assert "Иванов Иван" not in masked
    assert "1234 567890" not in masked
    assert masked == "Врач принял пациента [имя] ([ИДЕНТИФИКАТОР]) в кабинете № 4."