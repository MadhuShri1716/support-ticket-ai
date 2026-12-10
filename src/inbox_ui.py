"""Streamlit UI for the ticket inbox: a customer submit form and an agent inbox."""
import re

import pandas as pd
import streamlit as st

from src import db, emailer
from src.predict import predict_ticket
from src.rag import suggest_reply

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PRIORITY_BADGE = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}


def render_submit_form(categories):
    st.subheader("Submit a support ticket")
    st.caption("Customer view: the ticket is classified by the AI and saved to the inbox.")

    with st.form("submit_ticket", clear_on_submit=True):
        c1, c2 = st.columns(2)
        name = c1.text_input("Your name", max_chars=80)
        email = c2.text_input("Email", max_chars=120)
        subject = st.text_input("Subject", max_chars=150)
        message = st.text_area("Describe your issue", height=140, max_chars=3000)
        submitted = st.form_submit_button("Submit ticket", type="primary")

    if not submitted:
        return

    name, email, subject, message = (v.strip() for v in (name, email, subject, message))
    errors = []
    if not name:
        errors.append("Please enter your name.")
    if not EMAIL_RE.match(email):
        errors.append("Please enter a valid email address.")
    if not subject:
        errors.append("Please enter a subject.")
    if len(message) < 15:
        errors.append("Please describe the issue in at least 15 characters.")
    if errors:
        for e in errors:
            st.error(e)
        return

    text = f"{subject}. {message}"
    with st.spinner("Analyzing your ticket..."):
        pred = predict_ticket(text)
        try:
            ai_reply = suggest_reply(text)["reply"]
        except Exception:
            # Saving the ticket must never fail because the LLM is unavailable
            ai_reply = ""
    ticket_id = db.add_ticket(name, email, subject, message, pred, ai_reply)

    st.success(f"Ticket #{ticket_id} submitted. Our team will get back to you soon.")
    st.caption(f"Routed to **{pred['category']}** · priority **{pred['priority']}**")


def render_inbox(categories):
    st.subheader("Agent inbox")
    s = db.stats()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total tickets", s["total"])
    c2.metric("Open", s["open"])
    c3.metric("In progress", s["in_progress"])
    c4.metric("Resolved", s["resolved"])
    c5.metric("High priority (unresolved)", s["high_open"])

    if s["total"] == 0:
        st.info("No tickets yet. Submit one from the **Submit Ticket** tab.")
        return

    f1, f2, f3 = st.columns(3)
    status = f1.selectbox("Status", ["All"] + db.STATUSES, index=0)
    category = f2.selectbox("Team (category)", ["All"] + categories)
    priority = f3.selectbox("Priority", ["All", "high", "medium", "low"])
    rows = db.list_tickets(None if status == "All" else status,
                           None if category == "All" else category,
                           None if priority == "All" else priority)
    st.caption(f"{len(rows)} ticket(s) · sorted by priority, then oldest first")

    for t in rows:
        title = (f"{PRIORITY_BADGE.get(t['priority'], t['priority'])} · #{t['id']} · "
                 f"{t['subject']} · {t['category']} · {t['status']}"
                 + (" · 📧 replied" if t.get("email_sent_at") else ""))
        with st.expander(title):
            st.markdown(f"**From:** {t['customer_name']} ({t['customer_email']}) · "
                        f"**Received:** {t['created_at'].replace('T', ' ')}")
            st.text(t["message"])   # st.text shows customer text as plain text, never as markdown/HTML
            st.caption(f"AI prediction: {t['predicted_category']} "
                       f"({t['category_confidence']:.0%}) · {t['predicted_priority']} "
                       f"({t['priority_confidence']:.0%})")

            with st.form(f"edit_{t['id']}"):
                a, b, c = st.columns(3)
                new_cat = a.selectbox("Category", categories,
                                      index=categories.index(t["category"]) if t["category"] in categories else 0)
                prios = ["high", "medium", "low"]
                new_prio = b.selectbox("Priority", prios,
                                       index=prios.index(t["priority"]) if t["priority"] in prios else 1)
                new_status = c.selectbox("Status", db.STATUSES, index=db.STATUSES.index(t["status"]))
                reply = st.text_area("Reply to customer (AI draft, edit before sending)",
                                     value=t["final_reply"] or t["ai_reply"] or "", height=150)
                b1, b2, _ = st.columns([1, 2, 4])
                save = b1.form_submit_button("Save")
                send = b2.form_submit_button("Save & send reply 📧", type="primary",
                                             disabled=not emailer.is_configured())
                if save or send:
                    db.update_ticket(t["id"], new_cat, new_prio, new_status, reply)
                    if send:
                        if not reply.strip():
                            st.error("Write a reply before sending.")
                            st.stop()
                        try:
                            emailer.send_reply(t["customer_email"], t["customer_name"],
                                               t["id"], t["subject"], reply)
                            db.mark_email_sent(t["id"])
                        except Exception as e:
                            st.error(f"Saved, but the email could not be sent: {e}")
                            st.stop()
                    st.rerun()

            if t.get("email_sent_at"):
                st.success(f"📧 Reply emailed to {t['customer_email']} on "
                           f"{t['email_sent_at'].replace('T', ' ')}")
            elif not emailer.is_configured():
                st.caption("Email sending is off: add SMTP settings to .env to enable it.")

    with st.expander("📚 Agent corrections (new training data)"):
        corr = db.corrections()
        st.caption(f"Category corrected on {s['category_corrected']} ticket(s), "
                   f"priority on {s['priority_corrected']}. These rows can be added to the "
                   "training data to retrain the model.")
        if corr:
            st.dataframe(pd.DataFrame(corr), use_container_width=True, hide_index=True)
