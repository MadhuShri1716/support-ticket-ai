"""Load the trained models and predict category + priority for a ticket."""
from functools import lru_cache
from pathlib import Path

import joblib

MODELS = Path(__file__).resolve().parent.parent / "models"


@lru_cache
def _model(target):
    return joblib.load(MODELS / f"{target}_model.joblib")


def predict_ticket(text: str) -> dict:
    result = {}
    for target in ["category", "priority"]:
        model = _model(target)
        probs = model.predict_proba([text])[0]
        best = probs.argmax()
        result[target] = model.classes_[best]
        result[f"{target}_confidence"] = round(float(probs[best]), 3)
    return result
