"""Unified training, evaluation, and comparison for DistilBERT, BERT, and RoBERTa."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

MODEL_REGISTRY = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
}

ID2LABEL = {0: "Real", 1: "Fake"}
LABEL2ID = {"Real": 0, "Fake": 1}


class NewsTextDataset(Dataset):
    """Tokenized dataset for binary Real/Fake news classification."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def select_device() -> torch.device:
    """Choose CUDA, Apple MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(
    y_true: list[int], y_pred: list[int], y_prob_fake: list[float]
) -> dict:
    """Compute binary classification metrics and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    auc = roc_auc_score(y_true, y_prob_fake) if len(set(y_true)) > 1 else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "roc_auc": round(float(auc), 4),
        "confusion_matrix": cm,
    }


def evaluate_model(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[dict, float]:
    """Run inference on a DataLoader and return metrics + ms per sample."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob_fake: list[float] = []

    start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob_fake.extend(probs[:, 1].cpu().tolist())

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    ms_per_sample = elapsed_ms / max(1, len(y_true))
    return compute_metrics(y_true, y_pred, y_prob_fake), round(ms_per_sample, 3)


def dir_size_mb(path: Path) -> float:
    """Return total size of files in directory in megabytes."""
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def train_one_model(
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    device: torch.device,
) -> dict:
    """Fine-tune one transformer model, save best checkpoint, and evaluate."""
    hf_name = MODEL_REGISTRY[model_key]
    print(f"\n=== Training {model_key} ({hf_name}) on {device} ===")

    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_ds = NewsTextDataset(
        train_df["input_text"].tolist(),
        train_df["label"].astype(int).tolist(),
        tokenizer,
        max_length,
    )
    val_ds = NewsTextDataset(
        val_df["input_text"].tolist(),
        val_df["label"].astype(int).tolist(),
        tokenizer,
        max_length,
    )
    test_ds = NewsTextDataset(
        test_df["input_text"].tolist(),
        test_df["label"].astype(int).tolist(),
        tokenizer,
        max_length,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=max(1, total_steps),
    )

    save_dir = out_dir / "models" / model_key
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            loss = model(**inputs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

            if step % 50 == 0 or step == len(train_loader):
                print(
                    f"[{model_key}] Epoch {epoch}/{epochs} "
                    f"Step {step}/{len(train_loader)} "
                    f"Loss: {running_loss / step:.4f}"
                )

        val_metrics, _ = evaluate_model(model, val_loader, device)
        print(f"[{model_key}] Epoch {epoch} Val metrics: {val_metrics}")
        if val_metrics["f1"] >= best_val_f1:
            best_val_f1 = val_metrics["f1"]
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    train_time_sec = round(time.perf_counter() - train_start, 2)

    best_model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(device)
    test_metrics, avg_inference_ms = evaluate_model(best_model, test_loader, device)
    print(f"[{model_key}] Test metrics: {test_metrics} ({avg_inference_ms} ms/sample)")

    return {
        "model_key": model_key,
        "hf_name": hf_name,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "epochs": epochs,
        "max_length": max_length,
        "device": str(device),
        "train_time_sec": train_time_sec,
        "avg_inference_ms": avg_inference_ms,
        "model_size_mb": dir_size_mb(save_dir),
        "checkpoint_dir": str(save_dir),
        "test_metrics": test_metrics,
    }


def write_comparison_artifacts(results_dir: Path, entry_map: dict[str, dict]) -> None:
    """Persist merged JSON results and a Markdown summary table."""
    results_dir.mkdir(parents=True, exist_ok=True)
    ordered = [entry_map[k] for k in MODEL_REGISTRY if k in entry_map]

    with open(results_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump({"models": ordered}, f, indent=2)

    lines = [
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Latency (ms/sample) | Size (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in ordered:
        m = item["test_metrics"]
        lines.append(
            f"| {item['hf_name']} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | "
            f"{item['avg_inference_ms']:.2f} | {item['model_size_mb']:.1f} |"
        )
    (results_dir / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare transformer models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY.keys()),
        default=["distilbert", "bert", "roberta"],
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = select_device()

    # Load full splits then optionally stratify-sample without losing label column
    train_df = pd.read_csv(args.data_dir / "train.csv")
    val_df = pd.read_csv(args.data_dir / "val.csv")
    test_df = pd.read_csv(args.data_dir / "test.csv")

    if args.max_train_samples and args.max_train_samples < len(train_df):
        train_df = train_df.sample(n=args.max_train_samples, random_state=args.seed).reset_index(drop=True)
    if args.max_eval_samples:
        if args.max_eval_samples < len(val_df):
            val_df = val_df.sample(n=args.max_eval_samples, random_state=args.seed).reset_index(drop=True)
        if args.max_eval_samples < len(test_df):
            test_df = test_df.sample(n=args.max_eval_samples, random_state=args.seed).reset_index(drop=True)

    results_dir = args.artifacts_dir / "results"
    comp_path = results_dir / "model_comparison.json"
    entry_map: dict[str, dict] = {}
    if comp_path.exists():
        existing = json.loads(comp_path.read_text(encoding="utf-8"))
        for item in existing.get("models", []):
            entry_map[item["model_key"]] = item

    for key in args.models:
        entry_map[key] = train_one_model(
            model_key=key,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            out_dir=args.artifacts_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_length=args.max_length,
            device=device,
        )
        write_comparison_artifacts(results_dir, entry_map)


if __name__ == "__main__":
    main()
