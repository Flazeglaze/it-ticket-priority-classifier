"""Week 2: train two simple text models and compare them on validation."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
LEAK_PATTERN = r"\b(?:urgent|asap|priority|critical)\b"


def load_text(split: str) -> tuple[pd.Series, pd.Series]:
    """Load one split and return the input text and binary urgent label."""
    path = RAW_DIR / f"{split}.parquet"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run src/download_data.py first.")
    df = pd.read_parquet(path)
    text = (df["subject"].fillna("") + " " + df["body"].fillna("")).str.lower().str.strip()
    label = df["priority"].isin(["High", "Critical"]).astype(int)
    return text, label


def remove_leak_words(text: pd.Series) -> pd.Series:
    """Remove words that give the priority label away."""
    cleaned = text.str.replace(LEAK_PATTERN, " ", regex=True)
    return cleaned.str.replace(r"\s+", " ", regex=True).str.strip()


def make_models() -> dict[str, Pipeline]:
    """Return two simple text classifiers."""
    return {
        "TF-IDF + Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "TF-IDF + Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                ("clf", MultinomialNB()),
            ]
        ),
    }


def score(y_true: pd.Series, y_pred) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "false_alarms": int(fp),
        "missed_urgent": int(fn),
    }


def run() -> list[dict[str, float | int | str]]:
    train_text, train_y = load_text("train")
    val_text, val_y = load_text("validation")
    clean_train = remove_leak_words(train_text)
    clean_val = remove_leak_words(val_text)

    train_leak = int(train_text.str.contains(LEAK_PATTERN, regex=True).sum())
    val_leak = int(val_text.str.contains(LEAK_PATTERN, regex=True).sum())
    print(f"Train tickets with leak words: {train_leak} of {len(train_text)}")
    print(f"Validation tickets with leak words: {val_leak} of {len(val_text)}")

    rows = []
    for feature_name, x_train, x_val in (
        ("Raw text", train_text, val_text),
        ("Leak words removed", clean_train, clean_val),
    ):
        for model_name, model in make_models().items():
            model.fit(x_train, train_y)
            pred = model.predict(x_val)
            result = score(val_y, pred)
            rows.append({"features": feature_name, "model": model_name, **result})
            print(
                f"{feature_name:18s} | {model_name:31s} | "
                f"acc {result['accuracy']:.3f} | "
                f"P {result['precision']:.3f} | R {result['recall']:.3f} | "
                f"F1 {result['f1']:.3f} | "
                f"false alarms {result['false_alarms']} | "
                f"missed urgent {result['missed_urgent']}"
            )

    write_report(rows, len(train_text), train_leak, len(val_text), val_leak)
    return rows


def write_report(
    rows, train_size: int, train_leak: int, val_size: int, val_leak: int
) -> Path:
    lines = [
        "# Week 2 model results",
        "",
        "Two simple text models were trained on the train split and compared on the",
        "validation split. The test split was not used in Week 2.",
        "",
        "- Input: subject + body, lower case.",
        "- Features: TF-IDF, one-word and two-word phrases, words in at least 2 tickets.",
        "- Label: urgent (High + Critical) = 1, not urgent (Low + Medium) = 0.",
        "- Leak words removed: urgent, asap, priority, critical.",
        f"- Train tickets with leak words: {train_leak:,} of {train_size:,} "
        f"({train_leak / train_size * 100:.1f}%).",
        f"- Validation tickets with leak words: {val_leak:,} of {val_size:,} "
        f"({val_leak / val_size * 100:.1f}%).",
        f"- Validation tickets: {val_size:,}.",
        "",
        "## Results on validation",
        "",
        "| Features | Model | Accuracy | Precision (urgent) | Recall (urgent) | F1 (urgent) | False alarms | Missed urgent |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['features']} | {r['model']} | {r['accuracy']:.3f} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
            f"{r['false_alarms']} | {r['missed_urgent']} |"
        )

    best = max(rows, key=lambda r: r["f1"])
    raw_best = max((r for r in rows if r["features"] == "Raw text"), key=lambda r: r["f1"])
    clean_best = max(
        (r for r in rows if r["features"] == "Leak words removed"), key=lambda r: r["f1"]
    )
    drop = raw_best["f1"] - clean_best["f1"]

    lines += [
        "",
        "## How to read the table",
        "",
        "- **Precision (urgent):** when the model says urgent, how often it is right.",
        "  A low value means many false alarms.",
        "- **Recall (urgent):** how many real urgent tickets the model finds.",
        "  A low value means many urgent tickets are missed.",
        "- **False alarms:** not-urgent tickets marked urgent.",
        "- **Missed urgent:** urgent tickets marked not urgent.",
        "",
        "## Notes",
        "",
        f"- Best model on validation by F1 (urgent): **{best['model']}** with "
        f"**{best['features'].lower()}** (F1 {best['f1']:.3f}).",
        f"- Best raw-text model: {raw_best['model']} (F1 {raw_best['f1']:.3f}).",
        f"- Best cleaned-text model: {clean_best['model']} (F1 {clean_best['f1']:.3f}).",
        f"- F1 drop after removing leak words: {drop:.3f}.",
        "- The validation split is small (374 tickets), so small score differences",
        "  are noisy. Use the test split once, at the end of Week 4.",
        "",
    ]
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / "week2_results.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    run()
    print(f"\nReport saved to {REPORTS_DIR / 'week2_results.md'}")


if __name__ == "__main__":
    main()
