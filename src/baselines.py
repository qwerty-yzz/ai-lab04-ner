import json
import re
from pathlib import Path

# Регулярные выражения для трёх классов (Пункт 4.1)
REGEX_RULES = {
    "ПОЧТА": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-]*[a-zA-Z0-9]"),
    "ТЕЛЕФОН": re.compile(r"(?<!\d)(?:\+7|8)[\s\-]?\(?\d{3,4}\)?[\s\-]?\d{2,3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)"),
    # По условию берём только ОДИН формат идентификатора (полис ОМС)
    "ИДЕНТИФИКАТОР": re.compile(r"полис\s+\d{4}\s+\d{6}"),
}


def predict_regex(text: str) -> list[dict]:
    """Находит сущности в тексте по регулярным выражениям."""
    predictions = []
    for label, pattern in REGEX_RULES.items():
        for match in pattern.finditer(text):
            predictions.append(
                {
                    "start": match.start(),
                    "end": match.end(),
                    "label": label,
                    "text": match.group(0),
                }
            )
    # Сортируем по позиции в тексте
    predictions.sort(key=lambda x: x["start"])
    return predictions


def evaluate_entities(records: list[dict], target_classes: list[str]) -> dict:
    """Считает строгие TP, FP, FN, Precision, Recall, F1 по заданным классам."""
    stats = {cls: {"tp": 0, "fp": 0, "fn": 0} for cls in target_classes}

    for rec in records:
        gold_set = {
            (e["start"], e["end"], e["label"])
            for e in rec["entities"]
            if e["label"] in target_classes
        }
        pred_set = {
            (p["start"], p["end"], p["label"])
            for p in predict_regex(rec["text"])
            if p["label"] in target_classes
        }

        for item in gold_set & pred_set:
            stats[item[2]]["tp"] += 1
        for item in pred_set - gold_set:
            stats[item[2]]["fp"] += 1
        for item in gold_set - pred_set:
            stats[item[2]]["fn"] += 1

    results = {}
    for cls, s in stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        results[cls] = {
            "TP": tp,
            "FP": fp,
            "FN (пропуски)": fn,
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1": round(f1, 4),
        }
    return results


def main() -> None:
    test_path = Path("data/synthetic/test.jsonl")
    with test_path.open("r", encoding="utf-8") as f:
        test_records = [json.loads(line) for line in f]

    covered_classes = list(REGEX_RULES.keys())
    metrics = evaluate_entities(test_records, covered_classes)

    print("Результаты базового решения (Регулярные выражения, E0) на test.jsonl:\n")
    for cls, m in metrics.items():
        print(f"Класс {cls}: {m}")

    # Сохраняем метрики для итогового отчёта
    out_path = Path("reports/regex_metrics.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nМетрики сохранены в {out_path}")


if __name__ == "__main__":
    main()