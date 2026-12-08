import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.generate_data import ENTITY_CLASSES
from src.ner_utils import (
    ID2LABEL,
    LABEL2ID,
    LABEL_LIST,
    align_labels,
    decode_predictions_to_spans,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class NerDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int):
        self.items = []
        for rec in records:
            enc = tokenizer(
                rec["tokens"],
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            word_ids = enc.word_ids(batch_index=0)
            labels = align_labels(rec["bio_tags"], word_ids)
            self.items.append(
                {
                    "input_ids": enc["input_ids"].squeeze(0),
                    "attention_mask": enc["attention_mask"].squeeze(0),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "word_ids": word_ids,
                    "record": rec,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def collate_fn(batch: list[dict]) -> dict:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "word_ids": [b["word_ids"] for b in batch],
        "records": [b["record"] for b in batch],
    }


def evaluate_model(model, dataloader: DataLoader, device: torch.device) -> dict:
    model.eval()
    stats = {cls: {"tp": 0, "fp": 0, "fn": 0} for cls in ENTITY_CLASSES}
    correct_tokens = 0
    total_tokens = 0
    detailed_predictions = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].numpy()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()

            for pred_seq, label_seq, w_ids, rec in zip(
                preds, labels, batch["word_ids"], batch["records"]
            ):
                # Дополнительная метрика: доля верных токенов (без -100)
                valid_mask = label_seq != -100
                correct_tokens += int((pred_seq[valid_mask] == label_seq[valid_mask]).sum())
                total_tokens += int(valid_mask.sum())

                pred_spans = decode_predictions_to_spans(
                    pred_seq.tolist(), w_ids, rec["token_spans"]
                )
                for p in pred_spans:
                    p["text"] = rec["text"][p["start"] : p["end"]]

                gold_set = {(e["start"], e["end"], e["label"]) for e in rec["entities"]}
                pred_set = {(p["start"], p["end"], p["label"]) for p in pred_spans}

                for item in gold_set & pred_set:
                    stats[item[2]]["tp"] += 1
                for item in pred_set - gold_set:
                    stats[item[2]]["fp"] += 1
                for item in gold_set - pred_set:
                    stats[item[2]]["fn"] += 1

                detailed_predictions.append(
                    {
                        "id": rec["id"],
                        "text": rec["text"],
                        "gold_entities": rec["entities"],
                        "pred_entities": pred_spans,
                    }
                )

    per_class = {}
    total_tp, total_fp, total_fn = 0, 0, 0
    macro_p_list, macro_r_list, macro_f1_list = [], [], []

    for cls in ENTITY_CLASSES:
        tp, fp, fn = stats[cls]["tp"], stats[cls]["fp"], stats[cls]["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        macro_p_list.append(p)
        macro_r_list.append(r)
        macro_f1_list.append(f1)

        per_class[cls] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1": round(f1, 4),
        }

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    )

    return {
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(float(np.mean(macro_p_list)), 4),
        "macro_recall": round(float(np.mean(macro_r_list)), 4),
        "macro_f1": round(float(np.mean(macro_f1_list)), 4),
        "token_accuracy": round(correct_tokens / max(total_tokens, 1), 4),
        "total_missed_entities_fn": total_fn,
        "per_class": per_class,
        "predictions": detailed_predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Запуск: {cfg['run_name']} | Модель: {cfg['model_name']} | Устройство: {device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForTokenClassification.from_pretrained(
        cfg["model_name"],
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_ds = NerDataset(load_jsonl(Path("data/synthetic/train.jsonl")), tokenizer, cfg["max_length"])
    val_ds = NerDataset(load_jsonl(Path("data/synthetic/val.jsonl")), tokenizer, cfg["max_length"])
    test_ds = NerDataset(load_jsonl(Path("data/synthetic/test.jsonl")), tokenizer, cfg["max_length"])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_fn)

    optimizer = AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    best_val_f1 = -1.0
    best_weights = None
    best_epoch = 0

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_res = evaluate_model(model, val_loader, device)
        avg_loss = total_loss / len(train_loader)
        print(
            f"Эпоха {epoch:02d}/{cfg['epochs']:02d} | Loss: {avg_loss:.4f} | "
            f"Val Micro-F1: {val_res['micro_f1']:.4f} | Val Recall: {val_res['micro_recall']:.4f}"
        )

        if val_res["micro_f1"] >= best_val_f1:
            best_val_f1 = val_res["micro_f1"]
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    print(f"\nЛучшая эпоха на валидации: {best_epoch} (Val Micro-F1 = {best_val_f1:.4f})")
    model.load_state_dict(best_weights)

    test_res = evaluate_model(model, test_loader, device)
    print("\n=== Итоговые метрики на TEST ===")
    print(
        f"Micro-P: {test_res['micro_precision']} | Micro-R: {test_res['micro_recall']} | "
        f"Micro-F1: {test_res['micro_f1']} | Macro-F1: {test_res['macro_f1']} | "
        f"Token Acc: {test_res['token_accuracy']} | Пропусков (FN): {test_res['total_missed_entities_fn']}"
    )
    for cls, m in test_res["per_class"].items():
        print(f"  {cls:15s}: P={m['Precision']:.4f} R={m['Recall']:.4f} F1={m['F1']:.4f} (FN={m['FN']})")

    # Сохраняем метрики и предсказания для сравнения и анализа ошибок
    metrics_to_save = {k: v for k, v in test_res.items() if k != "predictions"}
    metrics_to_save["best_epoch"] = best_epoch
    metrics_to_save["config"] = cfg
    metrics_to_save["device"] = str(device)

    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/{cfg['run_name']}_metrics.json").write_text(
        json.dumps(metrics_to_save, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    Path(f"reports/{cfg['run_name']}_preds.json").write_text(
        json.dumps(test_res["predictions"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Сохранено в reports/{cfg['run_name']}_metrics.json и _preds.json")


if __name__ == "__main__":
    main()