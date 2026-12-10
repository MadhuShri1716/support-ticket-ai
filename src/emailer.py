"""Send reply emails to customers over SMTP (e.g. Gmail).

Settings come from .env (never hard-coded, never pushed to GitHub):
  SMTP_HOST=smtp.gmail.com
  SMTP_PORT=587
  SMTP_USER=yourname@gmail.com
  SMTP_PASSWORD=your_16_char_app_password
  SMTP_FROM_NAME=Support Team        (optional)
  SMTP_USE_TLS=true                  (optional, default true)
"""
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _settings():
    return {
        "host": os.getenv("SMTP_HOST", ""),
        "port": int(os.getenv("SMTP_PORT", "587")),
        "user": os.getenv("SMTP_USER", ""),
        "password": os.getenv("SMTP_PASSWORD", ""),
        "from_name": os.getenv("SMTP_FROM_NAME", "Support Team"),
        "tls": os.getenv("SMTP_USE_TLS", "true").lower() == "true",
    }


def is_configured() -> bool:
    s = _settings()
    return bool(s["host"] and s["user"])


def send_reply(to_email: str, customer_name: str, ticket_id: int, subject: str, reply: str):
    """Send the agent's reply. Raises an exception if sending fails."""
    s = _settings()
    if not is_configured():
        raise RuntimeError("Email is not configured. Add SMTP settings to .env.")

    msg = EmailMessage()
    # Remove line breaks so a ticket subject can never inject extra email headers
    clean_subject = " ".join(subject.split())[:150]
    msg["Subject"] = f"Re: [Ticket #{ticket_id}] {clean_subject}"
    msg["From"] = f"{s['from_name']} <{s['user']}>"
    msg["To"] = to_email
    msg.set_content(
        f"Hello {customer_name},\n\n{reply.strip()}\n\n"
        f"Ticket reference: #{ticket_id}\n"
        f"{s['from_name']}\n")

    with smtplib.SMTP(s["host"], s["port"], timeout=20) as server:
        if s["tls"]:
            server.starttls()
        if s["password"]:
            server.login(s["user"], s["password"])
        server.send_message(msg)
