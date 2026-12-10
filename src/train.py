"""Step 3: Train and compare classification models for ticket CATEGORY and PRIORITY.

Each model = TF-IDF features + a Scikit-learn classifier.
We compare Logistic Regression, Linear SVM and Random Forest, evaluate with
accuracy, precision, recall, F1-score and a confusion matrix, and save the best model.

Run:  python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "tickets_clean.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def make_models():
    tfidf = lambda: TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                    min_df=2, max_features=50000, sublinear_tf=True)
    return {
        "Logistic Regression": Pipeline([("tfidf", tfidf()),
                                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Linear SVM": Pipeline([("tfidf", tfidf()),
                                ("clf", LinearSVC(class_weight="balanced"))]),
        "Random Forest": Pipeline([("tfidf", tfidf()),
                                   ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                                  class_weight="balanced", random_state=42))]),
    }


def train_target(df, target, extra=None):
    print(f"\n===== Target: {target} =====")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df[target], test_size=0.2, random_state=42, stratify=df[target])
    if extra is not None and len(extra):
        # Agent-verified tickets go into TRAINING only, so the test set stays
        # the same and scores remain comparable with earlier runs.
        X_train = pd.concat([X_train, extra["text"]], ignore_index=True)
        y_train = pd.concat([y_train, extra[target]], ignore_index=True)
        print(f"Added {len(extra)} agent-verified tickets to training data")

    results, best_name, best_model, best_f1 = {}, None, None, -1
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        results[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
        print(f"{name:20s}  accuracy={acc:.3f}  macro-F1={f1:.3f}")
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    pred = best_model.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    print(f"\nBest model: {best_name}\n")
    print(classification_report(y_test, pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, xticks_rotation=60,
                                            cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix - {target} ({best_name})")
    plt.tight_layout()
    plt.savefig(REPORTS / f"confusion_matrix_{target}.png", dpi=120)
    plt.close()

    joblib.dump(best_model, MODELS / f"{target}_model.joblib", compress=3)
    return {"best_model": best_name, "comparison": results, "report": report,
            "feedback_rows": 0 if extra is None else len(extra)}


def main(extra=None):
    """extra: optional DataFrame with columns text, category, priority
    (agent-verified tickets from the inbox) added to the training data."""
    import shutil
    from datetime import datetime
    if (MODELS / "category_model.joblib").exists():          # keep a backup of the old models
        backup = MODELS / "backup"
        backup.mkdir(exist_ok=True)
        for f in ["category_model.joblib", "priority_model.joblib"]:
            shutil.copy2(MODELS / f, backup / f)
        if (REPORTS / "metrics.json").exists():
            shutil.copy2(REPORTS / "metrics.json", backup / "metrics.json")
    df = pd.read_csv(CLEAN)
    metrics = {t: train_target(df, t, extra) for t in ["category", "priority"]}
    metrics["trained_at"] = datetime.now().isoformat(timespec="seconds")
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nModels saved to {MODELS}, metrics to {REPORTS / 'metrics.json'}")


if __name__ == "__main__":
    main()
