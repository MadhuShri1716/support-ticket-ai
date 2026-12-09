"""Step 4: Basic RAG (Retrieval-Augmented Generation) reply assistant.

1. Knowledge base = help articles + a sample of past resolved tickets.
2. Each document is turned into an embedding (vector).
3. Vectors are stored in a FAISS index.
4. For a new ticket we retrieve the most similar documents and send them,
   together with the ticket, to the Gemini LLM to draft a reply.

Embeddings:
  - With GEMINI_API_KEY set -> Gemini embeddings (gemini-embedding-001)
  - Without a key           -> local TF-IDF + SVD vectors (so the app still works offline)

Run:  python src/rag.py --build        (build the index)
      python src/rag.py "my vpn is not connecting"
"""
import json
import os
import sys
from pathlib import Path

import faiss
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

ARTICLES = ROOT / "data" / "help_articles.json"
CLEAN = ROOT / "data" / "tickets_clean.csv"
RAG_DIR = ROOT / "models" / "rag"
EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
N_PAST_TICKETS = 1500        # offline (TF-IDF) mode
N_PAST_TICKETS_GEMINI = 300  # Gemini free tier allows ~100 embeddings/minute


def get_client():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    from google import genai
    return genai.Client(api_key=key)


# ---------- knowledge base ----------
def load_documents(n_past=N_PAST_TICKETS):
    docs = []
    for a in json.loads(ARTICLES.read_text(encoding="utf-8")):
        docs.append({"source": "Help article", "title": a["title"],
                     "category": a["category"], "text": f"{a['title']}. {a['content']}"})
    df = pd.read_csv(CLEAN).fillna("").sample(n_past, random_state=7)
    for _, r in df.iterrows():
        docs.append({"source": "Past ticket", "title": r["subject"] or "Past ticket",
                     "category": r["category"],
                     "text": f"Customer issue: {r['body']}\nAgent answer: {r['answer']}"})
    return docs


# ---------- embeddings ----------
def gemini_embed(client, texts, task):
    import time
    from google.genai import errors, types
    vectors = []
    for i in range(0, len(texts), 50):                       # API accepts batches
        for attempt in range(5):
            try:
                res = client.models.embed_content(
                    model=EMBED_MODEL, contents=texts[i:i + 50],
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=768))
                break
            except errors.ClientError as e:
                if e.code != 429 or attempt == 4:
                    raise
                print("  free-tier rate limit reached, waiting 60s...")
                time.sleep(60)
        vectors.extend(e.values for e in res.embeddings)
        if len(texts) > 50:
            print(f"  embedded {min(i + 50, len(texts))}/{len(texts)}")
    return np.array(vectors, dtype="float32")


def build_index():
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline

    RAG_DIR.mkdir(parents=True, exist_ok=True)
    client = get_client()
    docs = load_documents(N_PAST_TICKETS_GEMINI if client else N_PAST_TICKETS)
    texts = [d["text"] for d in docs]

    if client:
        method = "gemini"
        vectors = gemini_embed(client, texts, "RETRIEVAL_DOCUMENT")
    else:
        method = "tfidf"
        encoder = make_pipeline(TfidfVectorizer(stop_words="english", sublinear_tf=True),
                                TruncatedSVD(n_components=256, random_state=42))
        vectors = encoder.fit_transform(texts).astype("float32")
        joblib.dump(encoder, RAG_DIR / "tfidf_encoder.joblib")

    faiss.normalize_L2(vectors)                              # cosine similarity
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(RAG_DIR / "index.faiss"))
    (RAG_DIR / "docs.json").write_text(json.dumps({"method": method, "docs": docs}))
    print(f"Built FAISS index with {len(docs)} documents using {method} embeddings.")


# ---------- retrieval + generation ----------
_cache = {}


def _load():
    if not (RAG_DIR / "index.faiss").exists():
        build_index()
    if "index" not in _cache:
        meta = json.loads((RAG_DIR / "docs.json").read_text())
        _cache.update(index=faiss.read_index(str(RAG_DIR / "index.faiss")),
                      docs=meta["docs"], method=meta["method"])
        if meta["method"] == "tfidf":
            _cache["encoder"] = joblib.load(RAG_DIR / "tfidf_encoder.joblib")
    return _cache


def retrieve(query, k=3):
    c = _load()
    if c["method"] == "gemini":
        q = gemini_embed(get_client(), [query], "RETRIEVAL_QUERY")
    else:
        q = c["encoder"].transform([query]).astype("float32")
    faiss.normalize_L2(q)
    scores, ids = c["index"].search(q, k)
    return [{**c["docs"][i], "score": round(float(s), 3)} for s, i in zip(scores[0], ids[0])]


def suggest_reply(ticket, k=3):
    hits = retrieve(ticket, k)
    client = get_client()
    if not client:
        # Offline fallback: reuse the closest past agent answer
        past = next((h for h in hits if h["source"] == "Past ticket"), hits[0])
        reply = past["text"].split("Agent answer:")[-1].strip()
        return {"reply": reply, "sources": hits, "llm_used": False}

    context = "\n\n".join(f"[{i + 1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
    prompt = (
        "You are a helpful customer support agent. Write a short, polite reply "
        "(max 120 words) to the customer ticket below. Use ONLY the information in "
        "the context. If the context is not enough, ask for the details you need.\n\n"
        f"Context:\n{context}\n\nCustomer ticket:\n{ticket}\n\nReply:")
    res = client.models.generate_content(model=LLM_MODEL, contents=prompt)
    return {"reply": res.text.strip(), "sources": hits, "llm_used": True}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--build":
        build_index()
    else:
        out = suggest_reply(" ".join(sys.argv[1:]) or "I cannot connect to the VPN from home")
        print("Reply:\n", out["reply"], "\n\nSources:")
        for s in out["sources"]:
            print(f"  - [{s['score']}] {s['source']}: {s['title']}")
