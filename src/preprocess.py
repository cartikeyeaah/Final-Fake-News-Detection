"""Preprocess Fake.csv and True.csv into stratified train/val/test splits."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.text_utils import combine_title_and_text

DEFAULT_FAKE_PATH = Path("data/raw/Fake.csv")
DEFAULT_TRUE_PATH = Path("data/raw/True.csv")
DEFAULT_OUT_DIR = Path("data/processed")


def load_and_clean(
    fake_path: Path,
    true_path: Path,
    strip_source_leakage: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load raw CSV files, assign binary labels, clean text, and deduplicate."""
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 1
    fake_df["label_name"] = "Fake"
    true_df["label"] = 0
    true_df["label_name"] = "Real"

    raw_counts = {
        "fake_raw": int(len(fake_df)),
        "true_raw": int(len(true_df)),
        "total_raw": int(len(fake_df) + len(true_df)),
    }

    combined = pd.concat([true_df, fake_df], ignore_index=True)
    combined["title"] = combined["title"].fillna("")
    combined["text"] = combined["text"].fillna("")

    combined["input_text"] = [
        combine_title_and_text(t, b, strip_source_leakage=strip_source_leakage)
        for t, b in zip(combined["title"], combined["text"])
    ]

    # Drop blank articles and exact text duplicates to prevent train/test leakage.
    combined = combined[combined["input_text"].str.len() > 20].copy()
    after_empty = int(len(combined))
    combined = combined.drop_duplicates(subset=["input_text"]).reset_index(drop=True)

    stats = {
        **raw_counts,
        "after_empty_filter": after_empty,
        "after_deduplication": int(len(combined)),
        "duplicates_removed": int(after_empty - len(combined)),
        "strip_source_leakage": strip_source_leakage,
        "class_distribution": {
            "Real (0)": int((combined["label"] == 0).sum()),
            "Fake (1)": int((combined["label"] == 1).sum()),
        },
    }
    keep_cols = ["input_text", "label", "label_name", "subject", "date"]
    existing_cols = [c for c in keep_cols if c in combined.columns]
    return combined[existing_cols], stats


def split_and_save(
    df: pd.DataFrame,
    out_dir: Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    stats: dict | None = None,
) -> dict:
    """Create stratified train/val/test splits and save CSVs + metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)

    holdout_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=holdout_ratio,
        stratify=df["label"],
        random_state=seed,
    )
    relative_test_ratio = test_ratio / holdout_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    summary = {
        **(stats or {}),
        "seed": seed,
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }
    with open(out_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Fake/True news datasets.")
    parser.add_argument("--fake-path", type=Path, default=DEFAULT_FAKE_PATH)
    parser.add_argument("--true-path", type=Path, default=DEFAULT_TRUE_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-source-tags",
        action="store_true",
        help="Keep '(Reuters) -' prefixes instead of stripping source leakage.",
    )
    args = parser.parse_args()

    df, stats = load_and_clean(
        fake_path=args.fake_path,
        true_path=args.true_path,
        strip_source_leakage=not args.keep_source_tags,
    )
    summary = split_and_save(
        df=df,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        stats=stats,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
