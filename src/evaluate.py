import json
import random
from collections import Counter
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compute_micro_f1(records: list[dict]) -> float:
    tp = fp = fn = 0
    for rec in records:
        gold = {(e["start"], e["end"], e["label"]) for e in rec["gold_entities"]}
        pred = {(p["start"], p["end"], p["label"]) for p in rec["pred_entities"]}
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def bootstrap_ci(records: list[dict], n_iterations: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Считает 95% доверительный интервал для Micro-F1 методом бутстрэпа."""
    rng = random.Random(seed)
    scores = []
    n = len(records)
    for _ in range(n_iterations):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        scores.append(compute_micro_f1(sample))
    scores.sort()
    low = scores[int(0.025 * n_iterations)]
    high = scores[int(0.975 * n_iterations)]
    return round(low, 4), round(high, 4)


def analyze_confusion_and_errors(records: list[dict]) -> dict:
    """Классифицирует все ошибки: пропуск, ложное срабатывание, ошибка границ, путаница типов."""
    confusion = Counter()
    error_examples = []

    for rec in records:
        golds = rec["gold_entities"]
        preds = rec["pred_entities"]

        matched_gold = set()
        matched_pred = set()

        # 1. Точные совпадения
        for gi, g in enumerate(golds):
            for pi, p in enumerate(preds):
                if (g["start"], g["end"], g["label"]) == (p["start"], p["end"], p["label"]):
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    confusion[f"{g['label']} -> {p['label']} (OK)"] += 1

        # 2. Пересекающиеся диапазоны (ошибка границ или путаница типов)
        for gi, g in enumerate(golds):
            if gi in matched_gold:
                continue
            for pi, p in enumerate(preds):
                if pi in matched_pred:
                    continue
                overlap = max(0, min(g["end"], p["end"]) - max(g["start"], p["start"]))
                if overlap > 0:
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    if g["label"] == p["label"]:
                        err_type = "ОШИБКА_ГРАНИЦ"
                        confusion[f"{g['label']} -> {p['label']} (BOUNDARY)"] += 1
                    else:
                        err_type = "НЕВЕРНЫЙ_ТИП"
                        confusion[f"{g['label']} -> {p['label']} (TYPE_MISMATCH)"] += 1
                    error_examples.append(
                        {
                            "record_id": rec["id"],
                            "error_category": err_type,
                            "text": rec["text"],
                            "gold": g,
                            "pred": p,
                        }
                    )

        # 3. Оставшиеся ненайденные эталоны -> Пропуск (FN)
        for gi, g in enumerate(golds):
            if gi not in matched_gold:
                confusion[f"{g['label']} -> O (FN_MISS)"] += 1
                error_examples.append(
                    {
                        "record_id": rec["id"],
                        "error_category": "ПРОПУСК_СУЩНОСТИ",
                        "text": rec["text"],
                        "gold": g,
                        "pred": None,
                    }
                )

        # 4. Оставшиеся лишние предсказания -> Ложное срабатывание (FP)
        for pi, p in enumerate(preds):
            if pi not in matched_pred:
                confusion[f"O -> {p['label']} (FP_FALSE_ALARM)"] += 1
                error_examples.append(
                    {
                        "record_id": rec["id"],
                        "error_category": "ЛОЖНОЕ_СРАБАТЫВАНИЕ",
                        "text": rec["text"],
                        "gold": None,
                        "pred": p,
                    }
                )

    return {
        "confusion_counts": dict(confusion),
        "errors": error_examples,
    }


def main() -> None:
    scibert_preds = load_json(Path("reports/scibert_baseline_preds.json"))
    rubert_preds = load_json(Path("reports/rubert_finetuned_preds.json"))

    sci_ci = bootstrap_ci(scibert_preds)
    ru_ci = bootstrap_ci(rubert_preds)

    sci_analysis = analyze_confusion_and_errors(scibert_preds)
    ru_analysis = analyze_confusion_and_errors(rubert_preds)

    summary = {
        "scibert_95_ci": sci_ci,
        "rubert_95_ci": ru_ci,
        "scibert_confusion": sci_analysis["confusion_counts"],
        "rubert_confusion": ru_analysis["confusion_counts"],
        "rubert_errors_list": ru_analysis["errors"],
        "scibert_errors_sample": sci_analysis["errors"][:15],
    }

    out_path = Path("reports/detailed_evaluation.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"SciBERT 95% Bootstrap CI (Micro-F1): {sci_ci}")
    print(f"RuBERT  95% Bootstrap CI (Micro-F1): {ru_ci}\n")

    print("=== Матрица путаницы и границ RuBERT ===")
    for k, v in ru_analysis["confusion_counts"].items():
        print(f"  {k}: {v}")

    print(f"\nНайдено ошибок у RuBERT на тесте: {len(ru_analysis['errors'])}")
    print(f"Подробный разбор сохранён в {out_path}")


if __name__ == "__main__":
    main()