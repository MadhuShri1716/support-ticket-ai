"""FastAPI backend: REST endpoints for the ML models and the RAG reply assistant.

Run:  uvicorn api:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import json
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict_ticket
from src.rag import suggest_reply

app = FastAPI(title="AI Support Ticket Intelligence API")
METRICS = Path(__file__).parent / "reports" / "metrics.json"


class Ticket(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "AI Support Ticket Intelligence API. See /docs"}


@app.post("/predict")
def predict(ticket: Ticket):
    """Predict ticket category and priority."""
    return predict_ticket(ticket.text)


@app.post("/suggest-reply")
def reply(ticket: Ticket):
    """Retrieve related articles/past tickets and draft a reply (RAG)."""
    return suggest_reply(ticket.text)


@app.post("/analyze")
def analyze(ticket: Ticket):
    """Category + priority + suggested reply in one call."""
    return {**predict_ticket(ticket.text), **suggest_reply(ticket.text)}


@app.get("/metrics")
def metrics():
    """Model comparison results from training."""
    data = json.loads(METRICS.read_text())
    return {t: {"best_model": data[t]["best_model"], "comparison": data[t]["comparison"]}
            for t in ["category", "priority"]}
