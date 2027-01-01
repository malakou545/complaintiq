"""Schéma SQLite du domaine « réclamations » (cycle de vie, tickets, PII).

Base dédiée via env ``COMPLAINTS_DB`` (défaut ``data/processed/complaints.db``).

Choix d'anonymisation : chaque réclamation stocke ``text`` (original) ET
``anonymized_text``. Seul le texte anonymisé part vers le LLM
(``recommend.py``) et le réentraînement. Visibilité du texte original :
le client propriétaire, les agents, managers et admins — jamais exposé
en anonymisé inverse (on ne dé-anonymise pas).

Fichiers joints : stockés dans ``ATTACHMENTS_DIR`` (défaut
``data/attachments``), HORS du dossier statique ``api/static`` ;
téléchargement uniquement via ``GET /complaints/{id}/attachment`` après
vérification des droits.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("COMPLAINTS_DB", "data/processed/complaints.db"))
ATTACHMENTS_DIR = Path(os.getenv("ATTACHMENTS_DIR", "data/attachments"))

COMPLAINT_STATUSES = ("new", "in_progress", "resolved", "closed")
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024  # 5 Mo
ALLOWED_ATTACHMENT_EXT = {".csv", ".xlsx", ".xls", ".json", ".pdf", ".txt"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS complaints (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            text TEXT NOT NULL,
            anonymized_text TEXT,
            attachment_path TEXT,
            attachment_name TEXT,
            category TEXT,
            category_confidence REAL,
            urgency TEXT,
            urgency_score REAL,
            urgency_reasons TEXT,
            status TEXT NOT NULL DEFAULT 'new',
            escalated INTEGER NOT NULL DEFAULT 0,
            escalated_at TEXT,
            escalated_by TEXT,
            escalation_reason TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )"""
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(complaints)")}
    if "subject" not in cols:
        conn.execute("ALTER TABLE complaints ADD COLUMN subject TEXT")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS complaint_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_id TEXT NOT NULL,
            from_status TEXT,
            to_status TEXT NOT NULL,
            actor_id TEXT,
            note TEXT,
            created_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS complaint_messages (
            id TEXT PRIMARY KEY,
            complaint_id TEXT NOT NULL,
            author_id TEXT NOT NULL,
            author_role TEXT NOT NULL,
            body TEXT NOT NULL,
            is_draft INTEGER NOT NULL DEFAULT 0,
            client_rating INTEGER,
            client_feedback TEXT,
            rated_at TEXT,
            created_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS category_corrections (
            id TEXT PRIMARY KEY,
            complaint_id TEXT NOT NULL,
            old_category TEXT,
            new_category TEXT NOT NULL,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    return conn


def init_db() -> None:
    with _db():
        pass


# ------------------------------------------------------------------ helpers

def create_complaint(user_id: str, text: str, subject: str | None = None,
                     anonymized_text: str | None = None,
                     attachment_path: str | None = None,
                     attachment_name: str | None = None,
                     category: str | None = None,
                     category_confidence: float | None = None,
                     urgency: str | None = None,
                     urgency_score: float | None = None,
                     urgency_reasons: str | None = None) -> dict:
    cid = str(uuid.uuid4())
    now = _now()
    with _db() as conn:
        conn.execute(
            """INSERT INTO complaints
               (id, user_id, subject, text, anonymized_text, attachment_path,
                attachment_name, category, category_confidence, urgency,
                urgency_score, urgency_reasons, status, created_at,
                updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)""",
            (cid, user_id, subject, text, anonymized_text, attachment_path,
             attachment_name, category, category_confidence, urgency,
             urgency_score, urgency_reasons, now, now))
        conn.execute(
            """INSERT INTO complaint_events
               (complaint_id, from_status, to_status, actor_id, note,
                created_at) VALUES (?, NULL, 'new', ?, 'Dépôt', ?)""",
            (cid, user_id, now))
    return get_complaint(cid)


def get_complaint(complaint_id: str) -> dict | None:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
    return dict(row) if row else None


def list_complaints(user_id: str | None = None, status: str | None = None,
                    limit: int = 200, by_urgency: bool = False) -> list[dict]:
    """user_id=None → tous les tickets (staff) ; sinon uniquement les siens."""
    sql = "SELECT * FROM complaints"
    cond, params = [], []
    if user_id is not None:
        cond.append("user_id = ?")
        params.append(user_id)
    if status:
        cond.append("status = ?")
        params.append(status)
    if cond:
        sql += " WHERE " + " AND ".join(cond)
    if by_urgency:
        sql += " ORDER BY urgency_score IS NULL, urgency_score DESC, created_at DESC"
    else:
        sql += " ORDER BY created_at DESC"
    sql += " LIMIT ?"
    params.append(limit)
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def list_events(complaint_id: str) -> list[dict]:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT * FROM complaint_events WHERE complaint_id=? ORDER BY id",
            (complaint_id,)).fetchall()]


def attach_file(complaint_id: str, path: str, name: str) -> None:
    with _db() as conn:
        conn.execute(
            "UPDATE complaints SET attachment_path=?, attachment_name=?,"
            " updated_at=? WHERE id=?",
            (path, name, _now(), complaint_id))


def set_status(complaint_id: str, actor_id: str, new_status: str,
               note: str | None = None) -> dict | None:
    if new_status not in COMPLAINT_STATUSES:
        raise ValueError(f"Statut invalide (choix : {', '.join(COMPLAINT_STATUSES)})")
    c = get_complaint(complaint_id)
    if not c:
        return None
    now = _now()
    with _db() as conn:
        conn.execute(
            "UPDATE complaints SET status=?, updated_at=? WHERE id=?",
            (new_status, now, complaint_id))
        conn.execute(
            """INSERT INTO complaint_events
               (complaint_id, from_status, to_status, actor_id, note,
                created_at) VALUES (?, ?, ?, ?, ?, ?)""",
            (complaint_id, c["status"], new_status, actor_id, note, now))
    return get_complaint(complaint_id)


def escalate(complaint_id: str, actor_id: str, reason: str) -> dict | None:
    c = get_complaint(complaint_id)
    if not c:
        return None
    now = _now()
    with _db() as conn:
        conn.execute(
            """UPDATE complaints SET escalated=1, escalated_at=?,
               escalated_by=?, escalation_reason=?, updated_at=? WHERE id=?""",
            (now, actor_id, reason, now, complaint_id))
        conn.execute(
            """INSERT INTO complaint_events
               (complaint_id, from_status, to_status, actor_id, note,
                created_at) VALUES (?, ?, ?, ?, ?, ?)""",
            (complaint_id, c["status"], c["status"], actor_id,
             f"Escalade : {reason}", now))
    return get_complaint(complaint_id)


def add_message(complaint_id: str, author_id: str, author_role: str,
                body: str, is_draft: bool = False) -> dict:
    mid = str(uuid.uuid4())
    now = _now()
    with _db() as conn:
        conn.execute(
            """INSERT INTO complaint_messages
               (id, complaint_id, author_id, author_role, body, is_draft,
                created_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (mid, complaint_id, author_id, author_role, body,
             1 if is_draft else 0, now))
        conn.execute(
            "UPDATE complaints SET updated_at=? WHERE id=?",
            (now, complaint_id))
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute(
            "SELECT * FROM complaint_messages WHERE id=?", (mid,)).fetchone())


def list_messages(complaint_id: str) -> list[dict]:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT * FROM complaint_messages WHERE complaint_id=?"
            " ORDER BY created_at", (complaint_id,)).fetchall()]


def rate_message(message_id: str, rating: int, feedback: str | None) -> dict | None:
    """Notation 1-5 par le client propriétaire de la réclamation."""
    if not 1 <= rating <= 5:
        raise ValueError("Note entre 1 et 5")
    now = _now()
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "UPDATE complaint_messages SET client_rating=?, client_feedback=?,"
            " rated_at=? WHERE id=? AND is_draft=0 AND client_rating IS NULL",
            (rating, feedback, now, message_id))
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM complaint_messages WHERE id=?",
            (message_id,)).fetchone()
    return dict(row) if row else None


def record_category_correction(complaint_id: str, old_category: str | None,
                               new_category: str, user_id: str) -> dict:
    cid = str(uuid.uuid4())
    with _db() as conn:
        conn.execute(
            """INSERT INTO category_corrections
               (id, complaint_id, old_category, new_category, user_id,
                created_at) VALUES (?, ?, ?, ?, ?, ?)""",
            (cid, complaint_id, old_category, new_category, user_id, _now()))
        conn.execute(
            "UPDATE complaints SET category=?, updated_at=? WHERE id=?",
            (new_category, _now(), complaint_id))
    return {"id": cid}


def analytics_rows(since_iso: str | None = None) -> list[dict]:
    """Réclamations pour les tableaux de bord (agrégats, pas de contenu)."""
    sql = ("SELECT id, status, category, urgency, urgency_score, created_at,"
           " escalated FROM complaints")
    params: list = []
    if since_iso:
        sql += " WHERE created_at >= ?"
        params.append(since_iso)
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def resolution_events(since_iso: str | None = None) -> list[dict]:
    """Événements de passage en resolved/closed (délais de résolution)."""
    sql = ("SELECT complaint_id, to_status, created_at FROM complaint_events"
           " WHERE to_status IN ('resolved','closed')")
    params: list = []
    if since_iso:
        sql += " AND created_at >= ?"
        params.append(since_iso)
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def rating_stats(since_iso: str | None = None) -> dict:
    """Note moyenne et volume de notes clients (période optionnelle)."""
    sql = ("SELECT AVG(client_rating) AS avg_rating, COUNT(*) AS n"
           " FROM complaint_messages WHERE client_rating IS NOT NULL")
    params: list = []
    if since_iso:
        sql += (" AND created_at >= ?")
        params.append(since_iso)
    with _db() as conn:
        row = conn.execute(sql, params).fetchone()
    return {"avg_rating": row[0], "count": row[1] or 0}


def anonymized_samples(limit: int = 200) -> list[dict]:
    """Échantillon de textes ANONYMISÉS pour les recommandations LLM."""
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT id, anonymized_text AS text, category, urgency"
            " FROM complaints WHERE anonymized_text IS NOT NULL"
            " ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()]


def training_rows() -> list[dict]:
    """Textes anonymisés + labels effectifs pour le réentraînement.

    Label = correction de catégorie la plus récente si elle existe,
    sinon la catégorie prédite. Seul ``anonymized_text`` est utilisé.
    """
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            """SELECT c.id AS complaint_id, c.anonymized_text AS text,
                      COALESCE(
                        (SELECT cc.new_category FROM category_corrections cc
                         WHERE cc.complaint_id = c.id
                         ORDER BY cc.created_at DESC LIMIT 1),
                        c.category) AS label
               FROM complaints c
               WHERE c.anonymized_text IS NOT NULL""").fetchall()]


def save_attachment(complaint_id: str, filename: str, content: bytes) -> str:
    """Stocke un fichier joint hors du dossier public. Retourne le chemin."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_ATTACHMENT_EXT:
        raise ValueError(f"Extension non autorisée : {ext}")
    if len(content) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Fichier trop volumineux (max 5 Mo)")
    dest = ATTACHMENTS_DIR / f"{complaint_id}{ext}"
    dest.write_bytes(content)
    return str(dest)
