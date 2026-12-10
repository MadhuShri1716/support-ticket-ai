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
- **Ticket inbox (SQLite):** customers submit tickets through a form. Each ticket is classified and gets an AI-drafted reply, then is saved to the database. Agents see the tickets sorted by priority, can correct the AI's labels, edit the reply and update the status.
- **Email replies (SMTP):** agents send the reply to the customer by email from the inbox.
- **Live performance tracking:** tracks the AI's live accuracy on real tickets from agent feedback, compared with test-set accuracy. Agent-verified tickets can be used to retrain the models; old models are backed up first.
- **Dashboard (Streamlit):** has six tabs:
  - Try the AI (playground, nothing is saved)
  - Submit Ticket
  - Agent Inbox
  - Live Performance
  - Ticket Dashboard (dataset trends)
  - Model Performance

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
src/db.py                 SQLite storage for submitted tickets
src/emailer.py            send reply emails over SMTP
src/inbox_ui.py           submit form + agent inbox screens
src/live_ui.py            live performance + retraining screen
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

### Email (optional)
To send replies by email, add the `SMTP_*` settings from `.env.example` to `.env`. For Gmail:
1. Turn on 2-Step Verification.
2. Create an App Password at https://myaccount.google.com/apppasswords.
3. Use that 16-letter App Password as `SMTP_PASSWORD`, not your normal Gmail password.

Without these settings, the send button stays disabled.

## Possible improvements
- Fine-tune a transformer model (e.g. DistilBERT) for higher accuracy.
- Add evaluation for the RAG replies.
- Deploy on Streamlit Community Cloud.
