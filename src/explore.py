"""Week 1: explore the ticket dataset and print a summary."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
SPLITS = ("train", "validation", "test")
PRIORITY_ORDER = ["Low", "Medium", "High", "Critical"]
URGENT_WORDS = ["urgent", "asap", "immediately", "emergency", "outage", "down", "critical"]


def load() -> dict[str, pd.DataFrame]:
    data = {}
    for split in SPLITS:
        path = RAW_DIR / f"{split}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run src/download_data.py first.")
        data[split] = pd.read_parquet(path)
    return data


def save_chart(data: dict[str, pd.DataFrame]) -> Path:
    """Save a small, clean bar chart of the train priority counts."""
    train = data["train"]
    counts = train["priority"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
    colors = ["#2e7d32", "#f9a825", "#ef6c00", "#c62828"]

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=100)
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.62)
    ax.set_title("Train tickets by priority", fontsize=11, pad=8)
    ax.set_ylabel("Tickets", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.bar_label(bars, fontsize=8, padding=2)
    fig.tight_layout()

    chart = REPORTS_DIR / "priority_counts.png"
    fig.savefig(chart)
    plt.close(fig)

    # Reduce to 32 colors so the file stays small enough for Git.
    img = Image.open(chart).convert("RGB")
    img = img.convert("P", palette=Image.Palette.ADAPTIVE, colors=32)
    img.save(chart, optimize=True)
    return chart


def save_text_summary(data: dict[str, pd.DataFrame]) -> Path:
    """Save a text chart and summary so the result can live in Git."""
    train = data["train"]
    counts = train["priority"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
    largest = int(counts.max())

    lines = [
        "# Priority summary",
        "",
        "## Priority counts (train)",
        "",
        "| Priority | Tickets | Share | |",
        "|---|---:|---:|---|",
    ]
    for label in PRIORITY_ORDER:
        n = int(counts[label])
        share = n / len(train) * 100
        bar = "#" * max(1, round(30 * n / largest))
        lines.append(f"| {label} | {n} | {share:.1f}% | `{bar}` |")

    urgent = int(train["priority"].isin(["High", "Critical"]).sum())
    lines += [
        "",
        "## Binary label (train)",
        "",
        f"- urgent (High + Critical): {urgent}",
        f"- not urgent (Low + Medium): {len(train) - urgent}",
        "",
        "## Priority counts (validation and test)",
        "",
    ]
    for split in ("validation", "test"):
        c = data[split]["priority"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
        parts = ", ".join(f"{label} {int(c[label])}" for label in PRIORITY_ORDER)
        lines.append(f"- {split}: {parts}")

    text = (train["subject"] + " " + train["body"]).str.lower()
    leak = text.str.contains(r"priority|critical|urgent", regex=True)
    lines += [
        "",
        "## Label-word leak (train)",
        "",
        "Tickets with priority, critical, or urgent in the subject or body:",
        "",
        f"- {int(leak.sum())} of {len(train)} tickets ({leak.mean() * 100:.1f}%)",
    ]

    path = REPORTS_DIR / "priority_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    data = load()
    REPORTS_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("1. SHAPE")
    for split, df in data.items():
        print(f"  {split:10s} {df.shape[0]:5d} rows, {df.shape[1]} columns")
    print("  columns:", list(data["train"].columns))

    print("=" * 60)
    print("2. MISSING VALUES (train)")
    print(data["train"].isna().sum().to_string())

    print("=" * 60)
    print("3. PRIORITY COUNTS")
    for split, df in data.items():
        counts = df["priority"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
        pct = (counts / len(df) * 100).round(1)
        print(f"  {split}:")
        for label in PRIORITY_ORDER:
            print(f"    {label:9s} {counts[label]:5d}  ({pct[label]:.1f}%)")

    train = data["train"]
    urgent = train["priority"].isin(["High", "Critical"])
    print(f"  binary label (train): urgent {urgent.sum()} vs not urgent {(~urgent).sum()}")

    print("=" * 60)
    print("4. DUPLICATES (train)")
    print("  duplicate subject+body rows:", train.duplicated(subset=["subject", "body"]).sum())
    print("  duplicate subject only rows:", train.duplicated(subset=["subject"]).sum())

    print("=" * 60)
    print("5. TEXT LENGTH IN WORDS (train, median / max)")
    for col in ("subject", "body"):
        w = train[col].str.split().str.len()
        print(f"  {col:9s} median {w.median():.0f}  max {w.max():.0f}")

    print("=" * 60)
    print("6. URGENT-WORD CHECK (train, share of tickets with a word in subject+body)")
    text = (train["subject"] + " " + train["body"]).str.lower()
    has_word = text.apply(lambda t: any(word in t for word in URGENT_WORDS))
    labels = pd.Categorical(train["priority"], categories=PRIORITY_ORDER)
    print(pd.crosstab(has_word, labels))
    print("  If urgent tickets often use these words, the model can learn from text.")

    leak = train["subject"].str.contains(r"(?i)priority|critical|urgent", regex=True) | train[
        "body"
    ].str.contains(r"(?i)priority|critical|urgent", regex=True)
    print("  label-word leak (subject or body says priority/critical/urgent):", int(leak.sum()), "tickets")
    if leak.any():
        example = train.loc[leak, ["subject", "priority"]].head(3)
        for _, row in example.iterrows():
            print(f"    {row['priority']:9s} | {row['subject']}")

    print("=" * 60)
    print("7. SOURCE (train)")
    print(train["source"].value_counts().to_string())

    print("=" * 60)
    print("8. SAMPLE TICKETS")
    for label in PRIORITY_ORDER:
        row = train[train["priority"] == label].iloc[0]
        print(f"--- {label} ---")
        print("subject:", row["subject"])
        print("body:", row["body"][:300].replace("\n", " "))

    chart = save_chart(data)
    print(f"\nChart saved to {chart}")

    summary = save_text_summary(data)
    print(f"Summary saved to {summary}")


if __name__ == "__main__":
    main()
