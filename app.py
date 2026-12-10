"""Streamlit dashboard for the AI Support Ticket Intelligence Platform.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.inbox_ui import render_inbox, render_submit_form
from src.live_ui import render_live_performance
from src.predict import predict_ticket
from src.rag import get_client, suggest_reply

ROOT = Path(__file__).parent
st.set_page_config(page_title="AI Support Ticket Intelligence", page_icon="🎫", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "tickets_clean.csv")


@st.cache_data
def load_metrics():
    return json.loads((ROOT / "reports" / "metrics.json").read_text())


df = load_data()
metrics = load_metrics()

st.title("🎫 AI Support Ticket Intelligence Platform")
st.caption("Classifies support tickets by category and priority, and suggests replies using RAG + LLM.")

tab1, tab4, tab5, tab6, tab2, tab3 = st.tabs(["🧪 Try the AI", "📝 Submit Ticket", "📥 Agent Inbox",
                                              "📡 Live Performance", "📊 Ticket Dashboard",
                                              "📈 Model Performance"])

with tab6:
    render_live_performance()
CATEGORIES = sorted(df["category"].unique().tolist())

with tab4:
    render_submit_form(CATEGORIES)

with tab5:
    render_inbox(CATEGORIES)

# ---------------- Tab 1: Try the AI (playground, nothing is saved) ----------------
with tab1:
    st.caption("Test the AI on any text. Nothing is saved, so the inbox and live performance stay unaffected.")
    examples = {
        "Write your own": "",
        "Billing issue": "I was charged twice for my subscription this month. Please refund the extra payment.",
        "VPN problem": "Since this morning I cannot connect to the company VPN from home. It keeps showing an authentication error.",
        "Outage": "Your service has been down for the last two hours and our whole team cannot access the dashboard.",
        "Return request": "The headphones I received are damaged. I would like to return them and get a replacement.",
    }
    choice = st.selectbox("Try an example", list(examples))
    text = st.text_area("Customer ticket", value=examples[choice], height=130)

    if st.button("Analyze ticket", type="primary") and text.strip():
        pred = predict_ticket(text)
        c1, c2 = st.columns(2)
        c1.metric("Predicted category", pred["category"], f"{pred['category_confidence']:.0%} confidence",
                  delta_color="off")
        c2.metric("Predicted priority", pred["priority"].title(), f"{pred['priority_confidence']:.0%} confidence",
                  delta_color="off")

        with st.spinner("Finding related articles and drafting a reply..."):
            out = suggest_reply(text)
        st.subheader("💬 Suggested reply")
        st.info(out["reply"])
        if not out["llm_used"]:
            st.caption("No GEMINI_API_KEY found — showing the closest past agent answer instead of an LLM reply.")
        with st.expander("Retrieved context (RAG sources)"):
            for s in out["sources"]:
                st.markdown(f"**{s['source']} — {s['title']}** (similarity {s['score']})")
                st.write(s["text"])

# ---------------- Tab 2: Dashboard ----------------
with tab2:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total tickets", f"{len(df):,}")
    c2.metric("Categories", df["category"].nunique())
    c3.metric("High priority", f"{(df['priority'] == 'high').mean():.0%}")
    c4.metric("Avg. ticket length", f"{df['text_length'].mean():.0f} words")

    left, right = st.columns(2)
    counts = df["category"].value_counts().reset_index()
    left.plotly_chart(px.bar(counts, x="count", y="category", orientation="h",
                             title="Tickets per category").update_yaxes(autorange="reversed"),
                      use_container_width=True)
    right.plotly_chart(px.pie(df, names="priority", title="Priority split", hole=0.45),
                       use_container_width=True)

    cross = pd.crosstab(df["category"], df["priority"], normalize="index").mul(100).round(1)
    st.plotly_chart(px.bar(cross.reset_index().melt(id_vars="category", value_name="percent"),
                           x="category", y="percent", color="priority", barmode="stack",
                           title="Priority mix inside each category (%)"),
                    use_container_width=True)
    st.plotly_chart(px.histogram(df, x="text_length", nbins=50, title="Ticket length (words)"),
                    use_container_width=True)

# ---------------- Tab 3: Model performance ----------------
with tab3:
    for target in ["category", "priority"]:
        m = metrics[target]
        st.subheader(f"{target.title()} model — best: {m['best_model']}")
        comp = pd.DataFrame(m["comparison"]).T.reset_index(names="model")
        st.plotly_chart(px.bar(comp.melt(id_vars="model", var_name="metric"), x="model", y="value",
                               color="metric", barmode="group", range_y=[0, 1],
                               title="Model comparison (test set)"),
                        use_container_width=True)
        rep = pd.DataFrame(m["report"]).T.drop(index=["accuracy"], errors="ignore").round(3)
        st.dataframe(rep, use_container_width=True)
        cm = ROOT / "reports" / f"confusion_matrix_{target}.png"
        if cm.exists():
            st.image(str(cm), caption=f"Confusion matrix — {target}", width=600)

st.sidebar.header("About")
st.sidebar.write("Python · Pandas · Scikit-learn · FAISS · Gemini API · FastAPI · Streamlit")
st.sidebar.write("LLM replies: " + ("✅ Gemini connected" if get_client() else "⚠️ offline mode (add GEMINI_API_KEY to .env)"))
