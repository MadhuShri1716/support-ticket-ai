# AI Support Ticket Intelligence Platform

A web app that analyses customer support tickets, **automatically sorts them by category and priority** using machine learning, and **suggests replies** using a basic RAG (Retrieval-Augmented Generation) pipeline with an LLM API.

**Tech stack:** Python, Pandas, Scikit-learn, FAISS, Google Gemini API, FastAPI, Streamlit, Plotly

---

## Features
- **Data cleaning & EDA:** cleans ~12K English support tickets and analyses categories, priorities and ticket length.
- **Ticket classification:** TF-IDF features with Logistic Regression, Linear SVM and Random Forest, compared on a held-out test set.
  - 10 categories (Technical Support, Billing and Payments, IT Support, …)
  - 3 priorities (low / medium / high)
- **Model evaluation:** accuracy, precision, recall, F1-score and confusion matrix.
- **RAG reply assistant:**
  - Finds the most similar help articles and past tickets with embeddings and FAISS.
  - Sends them to Gemini to draft a reply.
- **REST API (FastAPI):** `/predict`, `/suggest-reply`, `/analyze`, `/metrics`.
- **Dashboard (Streamlit):** has three tabs:
  - Analyze a ticket
  - Ticket trends
  - Model performance

## Results (20% test set)
| Target | Best model | Accuracy | Macro F1 |
|---|---|---|---|
| Category (10 classes) | Random Forest | 0.56 | 0.57 |
| Priority (3 classes) | Random Forest | 0.65 | 0.63 |

Logistic Regression scored 0.46 accuracy on category and Linear SVM scored 0.56. All numbers are in `reports/metrics.json`.

## Project structure
```
data/help_articles.json   knowledge base help articles (for RAG)
src/prepare_data.py       data cleaning
src/eda.py                exploratory data analysis -> reports/*.png
src/train.py              train + compare + evaluate models -> models/
src/predict.py            load models and predict
src/rag.py                embeddings + FAISS retrieval + Gemini reply
api.py                    FastAPI backend
app.py                    Streamlit dashboard
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

# Dataset: Tobi-Bueck/customer-support-tickets (Hugging Face, CC BY-NC 4.0)
curl.exe -L -o data/tickets_raw.csv https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/resolve/main/dataset-tickets-multi-lang-4-20k.csv

python src/prepare_data.py
python src/eda.py
python src/train.py
python src/rag.py --build

streamlit run app.py              # dashboard  -> http://localhost:8501
uvicorn api:app --reload          # REST API   -> http://127.0.0.1:8000/docs
```

### LLM key (optional)
Copy `.env.example` to `.env` and add a free Gemini key from https://aistudio.google.com/apikey, then run `python src/rag.py --build` again.
- **With a key:** retrieval uses Gemini embeddings (`gemini-embedding-001`) and replies are written by `gemini-3.5-flash-lite`. The free tier allows about 100 embeddings per minute, so the index uses 14 help articles + 300 past tickets and takes about 4 minutes to build.
- **Without a key:** the app still works. Retrieval uses local TF-IDF + SVD vectors, and the reply is the closest past agent answer.

## Possible improvements
- Fine-tune a transformer model (e.g. DistilBERT) for higher accuracy.
- Add evaluation for the RAG replies.
- Deploy on Streamlit Community Cloud.
