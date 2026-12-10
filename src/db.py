"""SQLite storage for submitted tickets (ticket inbox).

Every query uses parameter placeholders (?) so user input is never
inserted into SQL directly (prevents SQL injection).
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.db"

STATUSES = ["Open", "In Progress", "Resolved"]
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    resolved_at         TEXT,
    customer_name       TEXT NOT NULL,
    customer_email      TEXT NOT NULL,
    subject             TEXT NOT NULL,
    message             TEXT NOT NULL,
    predicted_category  TEXT,
    category_confidence REAL,
    predicted_priority  TEXT,
    priority_confidence REAL,
    category            TEXT,          -- final value (agent can correct it)
    priority            TEXT,          -- final value (agent can correct it)
    ai_reply            TEXT,
    final_reply         TEXT,
    status              TEXT NOT NULL DEFAULT 'Open'
);
"""


def _now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(SCHEMA)
        # Upgrade older databases created before the email feature existed
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(tickets)")}
        for col in ("email_sent_at", "reviewed_at"):
            if col not in cols:
                conn.execute(f"ALTER TABLE tickets ADD COLUMN {col} TEXT")
                if col == "reviewed_at":   # tickets saved before this column existed
                    conn.execute("UPDATE tickets SET reviewed_at = updated_at "
                                 "WHERE updated_at != created_at")
        yield conn
        conn.commit()
    finally:
        conn.close()


def add_ticket(name, email, subject, message, pred, ai_reply):
    now = _now()
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO tickets (created_at, updated_at, customer_name, customer_email,
                   subject, message, predicted_category, category_confidence,
                   predicted_priority, priority_confidence, category, priority, ai_reply, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Open')""",
            (now, now, name, email, subject, message,
             pred["category"], pred["category_confidence"],
             pred["priority"], pred["priority_confidence"],
             pred["category"], pred["priority"], ai_reply))
        return cur.lastrowid


def list_tickets(status=None, category=None, priority=None):
    sql, params = "SELECT * FROM tickets WHERE 1=1", []
    if status:
        sql += " AND status = ?"
        params.append(status)
    if category:
        sql += " AND category = ?"
        params.append(category)
    if priority:
        sql += " AND priority = ?"
        params.append(priority)
    with connect() as conn:
        rows = [dict(r) for r in conn.execute(sql, params)]
    # Most urgent first, then oldest first (waiting longest)
    return sorted(rows, key=lambda r: (PRIORITY_ORDER.get(r["priority"], 9), r["created_at"]))


def update_ticket(ticket_id, category, priority, status, final_reply):
    if status not in STATUSES:
        raise ValueError("Invalid status")
    now = _now()
    with connect() as conn:
        conn.execute(
            """UPDATE tickets
               SET category = ?, priority = ?, status = ?, final_reply = ?, updated_at = ?,
                   reviewed_at = COALESCE(reviewed_at, ?),
                   resolved_at = CASE WHEN ? = 'Resolved' THEN COALESCE(resolved_at, ?) ELSE NULL END
               WHERE id = ?""",
            (category, priority, status, final_reply, now, now, status, now, ticket_id))


def mark_email_sent(ticket_id):
    with connect() as conn:
        conn.execute("UPDATE tickets SET email_sent_at = ? WHERE id = ?", (_now(), ticket_id))


def stats():
    """Numbers for the inbox header and for measuring the AI."""
    with connect() as conn:
        r = conn.execute(
            """SELECT COUNT(*) AS total,
                      SUM(status = 'Open') AS open,
                      SUM(status = 'In Progress') AS in_progress,
                      SUM(status = 'Resolved') AS resolved,
                      SUM(priority = 'high' AND status != 'Resolved') AS high_open,
                      SUM(category != predicted_category) AS category_corrected,
                      SUM(priority != predicted_priority) AS priority_corrected
               FROM tickets""").fetchone()
    return {k: (r[k] or 0) for k in r.keys()}


def corrections():
    """Tickets where the agent changed the AI's label: new training data."""
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            """SELECT id, subject, message, predicted_category, category,
                      predicted_priority, priority
               FROM tickets
               WHERE category != predicted_category OR priority != predicted_priority""")]


def all_tickets():
    """Every submitted ticket (for live charts)."""
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM tickets ORDER BY created_at")]


def reviewed_tickets():
    """Tickets an agent has saved at least once: their labels are human-verified."""
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM tickets WHERE reviewed_at IS NOT NULL ORDER BY reviewed_at")]
