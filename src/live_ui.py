"""Live Performance tab: tracks the AI on REAL submitted tickets, using agent feedback.

- Live accuracy  = how often the agent kept the AI's category / priority
- Reply usage    = how often the AI-drafted reply was sent without edits
- Live charts    = submitted tickets by team, priority, status and day
- Retrain        = add agent-verified tickets to the training data and retrain
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src import db

ROOT = Path(__file__).resolve().parent.parent
MIN_REVIEWED_TO_RETRAIN = 5


def _pct(x):
    return "—" if x is None else f"{x:.0%}"


def render_live_performance():
    st.subheader("Live performance on submitted tickets")
    st.caption("Updates every time a customer submits a ticket or an agent saves one. "
               "An agent's saved category/priority is treated as the correct answer.")

    tickets = pd.DataFrame(db.all_tickets())
    if tickets.empty:
        st.info("No submitted tickets yet. Submit some from the **Submit Ticket** tab.")
        return

    reviewed = tickets[tickets["reviewed_at"].notna()]
    n_rev = len(reviewed)
    cat_acc = (reviewed["category"] == reviewed["predicted_category"]).mean() if n_rev else None
    pri_acc = (reviewed["priority"] == reviewed["predicted_priority"]).mean() if n_rev else None

    replied = reviewed[reviewed["final_reply"].fillna("").str.strip() != ""]
    unchanged = (replied["final_reply"].str.strip() == replied["ai_reply"].fillna("").str.strip())
    reply_kept = unchanged.mean() if len(replied) else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Submitted tickets", len(tickets))
    c2.metric("Reviewed by agents", n_rev)
    c3.metric("Live category accuracy", _pct(cat_acc))
    c4.metric("Live priority accuracy", _pct(pri_acc))
    c5.metric("AI replies sent unedited", _pct(reply_kept))

    # Compare live accuracy with the offline test-set accuracy from training
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    test_cat = metrics["category"]["comparison"][metrics["category"]["best_model"]]["accuracy"]
    test_pri = metrics["priority"]["comparison"][metrics["priority"]["best_model"]]["accuracy"]
    if n_rev:
        comp = pd.DataFrame({
            "target": ["Category", "Category", "Priority", "Priority"],
            "source": ["Test set (training)", "Live (agent feedback)"] * 2,
            "accuracy": [test_cat, cat_acc, test_pri, pri_acc]})
        st.plotly_chart(px.bar(comp, x="target", y="accuracy", color="source", barmode="group",
                               range_y=[0, 1], text_auto=".0%",
                               title=f"Test-set vs live accuracy (live based on {n_rev} reviewed ticket(s))"),
                        use_container_width=True)
        if n_rev < 20:
            st.caption("⚠️ Few reviewed tickets so far: live accuracy will be noisy until more are reviewed.")
    else:
        st.info("No tickets reviewed yet. Open a ticket in the **Agent Inbox** and click Save "
                "to give feedback on the AI's prediction.")

    left, right = st.columns(2)
    left.plotly_chart(px.histogram(tickets, y="category", title="Submitted tickets per team")
                      .update_yaxes(categoryorder="total ascending"), use_container_width=True)
    right.plotly_chart(px.pie(tickets, names="priority", hole=0.45, title="Submitted tickets by priority"),
                       use_container_width=True)
    left, right = st.columns(2)
    left.plotly_chart(px.histogram(tickets, x="status", title="Ticket status",
                                   category_orders={"status": db.STATUSES}), use_container_width=True)
    per_day = (tickets.assign(day=pd.to_datetime(tickets["created_at"]).dt.strftime("%d %b %Y"))
               .groupby("day", sort=False).size())
    right.plotly_chart(px.bar(per_day.reset_index(name="tickets"), x="day", y="tickets",
                              title="Tickets submitted per day").update_xaxes(type="category"),
                       use_container_width=True)

    if n_rev:
        with st.expander("Where the AI was wrong (category)"):
            wrong = reviewed[reviewed["category"] != reviewed["predicted_category"]]
            if wrong.empty:
                st.write("No category mistakes so far.")
            else:
                st.dataframe(wrong[["id", "subject", "predicted_category", "category"]]
                             .rename(columns={"predicted_category": "AI said", "category": "Agent set"}),
                             hide_index=True, use_container_width=True)

    _render_retrain(reviewed, metrics)


def _render_retrain(reviewed, metrics):
    st.divider()
    st.subheader("🔁 Retrain with agent feedback")
    trained_at = metrics.get("trained_at", "the original training run")
    used = metrics["category"].get("feedback_rows", 0)
    st.caption(f"Models last trained: {str(trained_at).replace('T', ' ')} · "
               f"agent-verified tickets used then: {used}. "
               "Reviewed tickets are added to the training data only; the test set stays the same "
               "so the new scores are comparable. The old models are backed up first.")

    n = len(reviewed)
    if n < MIN_REVIEWED_TO_RETRAIN:
        st.info(f"Review at least {MIN_REVIEWED_TO_RETRAIN} tickets to enable retraining "
                f"({n} reviewed so far).")
        return

    if st.button(f"Retrain models with {n} agent-verified ticket(s)", type="primary"):
        from src import train
        from src.predict import _model
        extra = pd.DataFrame({
            "text": reviewed["subject"] + ". " + reviewed["message"],
            "category": reviewed["category"],
            "priority": reviewed["priority"]})
        before = {t: metrics[t]["comparison"][metrics[t]["best_model"]]["accuracy"]
                  for t in ["category", "priority"]}
        with st.spinner("Retraining (about 1-2 minutes)..."):
            train.main(extra)
        _model.cache_clear()          # make the app use the new models
        st.cache_data.clear()
        new = json.loads((ROOT / "reports" / "metrics.json").read_text())
        after = {t: new[t]["comparison"][new[t]["best_model"]]["accuracy"] for t in ["category", "priority"]}
        st.success("Retrained. Test-set accuracy: "
                   f"category {before['category']:.1%} → {after['category']:.1%}, "
                   f"priority {before['priority']:.1%} → {after['priority']:.1%}.")
