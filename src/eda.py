"""Step 2: Exploratory Data Analysis (EDA). Saves charts to reports/.

Run:  python src/eda.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "tickets_clean.csv"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def save_bar(series, title, filename, color="#2b6cb0"):
    plt.figure(figsize=(9, 4.5))
    series.plot(kind="barh", color=color)
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel("Number of tickets")
    plt.tight_layout()
    plt.savefig(REPORTS / filename, dpi=120)
    plt.close()


def main():
    df = pd.read_csv(CLEAN)

    print("Shape:", df.shape)
    print("\nTickets per category:\n", df["category"].value_counts())
    print("\nTickets per priority:\n", df["priority"].value_counts())
    print("\nTicket length (words):\n", df["text_length"].describe().round(1))
    print("\nPriority share inside each category (%):")
    print((pd.crosstab(df["category"], df["priority"], normalize="index") * 100).round(1))

    save_bar(df["category"].value_counts(), "Tickets per category", "category_counts.png")
    save_bar(df["priority"].value_counts(), "Tickets per priority", "priority_counts.png", "#dd6b20")
    save_bar(df["type"].value_counts(), "Tickets per type", "type_counts.png", "#38a169")

    plt.figure(figsize=(8, 4))
    df["text_length"].clip(upper=300).plot(kind="hist", bins=40, color="#805ad5")
    plt.title("Ticket length distribution (words)")
    plt.xlabel("Words")
    plt.tight_layout()
    plt.savefig(REPORTS / "text_length.png", dpi=120)
    plt.close()

    print(f"\nCharts saved to {REPORTS}")


if __name__ == "__main__":
    main()
