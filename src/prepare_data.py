"""Step 1: Load the raw ticket dataset, clean it, and save a clean CSV.

Run:  python src/prepare_data.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "tickets_raw.csv"
CLEAN = ROOT / "data" / "tickets_clean.csv"


def clean_text(text: str) -> str:
    """Lowercase-free light cleaning: remove placeholders, extra spaces."""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)          # placeholders like <name>, <tel_num>
    text = re.sub(r"\\n|\n", " ", text)          # newlines
    text = re.sub(r"\s+", " ", text)              # repeated whitespace
    return text.strip()


def main():
    df = pd.read_csv(RAW)
    print(f"Raw rows: {len(df)}")

    # Keep English tickets only
    df = df[df["language"] == "en"].copy()

    # Keep the columns we need
    df = df[["subject", "body", "answer", "type", "queue", "priority"]]

    # Handle missing values
    df["subject"] = df["subject"].fillna("")
    df = df.dropna(subset=["body", "answer"])

    # Clean text
    for col in ["subject", "body", "answer"]:
        df[col] = df[col].apply(clean_text)

    # One text field for the model: subject + body
    df["text"] = (df["subject"] + ". " + df["body"]).str.strip(". ")

    # Remove empty and duplicate tickets
    df = df[df["text"].str.len() > 20]
    df = df.drop_duplicates(subset=["text"])

    # Simple extra features for EDA
    df["text_length"] = df["text"].str.split().str.len()

    df = df.rename(columns={"queue": "category"})
    df.to_csv(CLEAN, index=False)
    print(f"Clean rows: {len(df)}  ->  saved to {CLEAN}")


if __name__ == "__main__":
    main()
