"""Authentification JWT + gestion des utilisateurs et rôles (SQLite).

- Mots de passe hashés avec bcrypt.
- Tokens JWT signés (HS256) avec expiration configurable.
- Secret via env ``JWT_SECRET`` ; en dev, repli sur une valeur par défaut
  avec avertissement (à changer en production).
- Rôles : ``client``, ``agent``, ``manager``, ``ds``, ``admin``.
  À l'inscription, l'utilisateur choisit parmi client/agent/manager/ds ;
  ``admin`` n'est jamais auto-attribué. ``client`` est actif immédiatement,
  les autres rôles restent ``pending`` jusqu'à validation par un admin.
- Les permissions sont revérifiées en base à chaque requête (via
  ``get_user``) : un changement de rôle/statut est effectif sans
  re-login, et un token volé reste lié au compte.
- Bootstrap optionnel : ``AUTH_BOOTSTRAP_USER`` / ``AUTH_BOOTSTRAP_PASSWORD``
  crée (ou promeut admin) le premier compte au démarrage.
"""

from __future__ import annotations

import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bcrypt
import jwt

DB_PATH = Path(os.getenv("AUTH_DB", "data/processed/users.db"))
JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", str(60 * 24)))

ROLES = ("client", "agent", "manager", "ds", "admin")
SELF_ROLES = ("client", "agent", "manager", "ds")  # choix à l'inscription
STATUSES = ("active", "pending", "suspended")
STAFF_ROLES = ("agent", "manager", "ds", "admin")

# Profil client : identité de contact pour le traitement du dossier.
# Jamais envoyé au LLM, aux logs, aux tableaux de bord ni au réentraînement.
PROFILE_FIELDS = ("first_name", "last_name", "email", "phone", "city",
                  "client_ref")
PROFILE_REQUIRED = ("first_name", "last_name", "email", "phone", "city")
_PROFILE_MAXLEN = {"first_name": 80, "last_name": 80, "email": 120,
                   "phone": 30, "city": 100, "client_ref": 60}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_dev_warned = False


def _secret() -> str:
    global _dev_warned
    if JWT_SECRET:
        return JWT_SECRET
    if not _dev_warned:
        print("[warn] JWT_SECRET non défini — utilisation d'un secret de dev "
              "(définir JWT_SECRET en production)")
        _dev_warned = True
    return "complaintiq-dev-secret-change-me"


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    # Migration : ajout role + status sans perdre les comptes existants.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
    if "role" not in cols:
        conn.execute(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'client'")
    if "status" not in cols:
        conn.execute(
            "ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
    # Migration : colonnes du profil client (NULL = non renseigné,
    # les comptes existants restent valides).
    for col in PROFILE_FIELDS:
        if col not in cols:
            conn.execute(f"ALTER TABLE users ADD COLUMN {col} TEXT")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor_id TEXT,
            action TEXT NOT NULL,
            target TEXT,
            detail TEXT,
            created_at TEXT NOT NULL
        )"""
    )
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:
        return False


def create_user(username: str, password: str, role: str = "client") -> dict:
    """Crée un utilisateur ; lève ValueError si invalide ou déjà pris.

    ``role`` doit être dans SELF_ROLES (admin interdit à l'inscription).
    client → status 'active' ; les autres rôles → 'pending'.
    """
    username = username.strip()
    if not (3 <= len(username) <= 32) or not username.replace("_", "").isalnum():
        raise ValueError("Username invalide (3-32 chars, alphanum + _)")
    if len(password) < 8:
        raise ValueError("Mot de passe trop court (min 8 caractères)")
    if role not in SELF_ROLES:
        raise ValueError(f"Rôle invalide (choix : {', '.join(SELF_ROLES)})")
    status = "active" if role == "client" else "pending"
    with _db() as conn:
        try:
            conn.execute(
                "INSERT INTO users (id, username, password_hash, role, status,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), username, hash_password(password),
                 role, status, _now()))
        except sqlite3.IntegrityError:
            raise ValueError("Ce nom d'utilisateur est déjà pris") from None
    return {"username": username, "role": role, "status": status}


def _row_to_user(row: sqlite3.Row) -> dict:
    keys = row.keys()
    return {k: row[k] for k in keys}


def get_user(username: str) -> dict | None:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return _row_to_user(row) if row else None


def get_user_by_id(user_id: str) -> dict | None:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row) if row else None


def profile_complete(user: dict) -> bool:
    """True si les champs requis du profil client sont renseignés."""
    return all((user.get(k) or "").strip() for k in PROFILE_REQUIRED)


def public_profile(user: dict) -> dict:
    """Sous-ensemble du profil exposable (client lui-même, agent, admin)."""
    return {k: user.get(k) for k in PROFILE_FIELDS}


def set_profile(user: dict, data: dict) -> dict:
    """Met à jour le profil de ``user`` (champs fournis uniquement).

    Valeurs vides → NULL. Lève ValueError sur format invalide.
    Les valeurs ne sont jamais journalisées (PII).
    """
    updates = {}
    for key, raw in data.items():
        if key not in PROFILE_FIELDS or raw is None:
            continue
        value = str(raw).strip()[: _PROFILE_MAXLEN[key]]
        if key == "email" and value and not _EMAIL_RE.match(value):
            raise ValueError("Adresse e-mail invalide")
        if key == "phone" and value and not re.fullmatch(
                r"[+()\-.\d\s]{6,30}", value):
            raise ValueError("Numéro de téléphone invalide")
        updates[key] = value or None
    if not updates:
        raise ValueError("Aucun champ de profil fourni")
    cols = ", ".join(f"{k}=?" for k in updates)
    with _db() as conn:
        conn.execute(f"UPDATE users SET {cols} WHERE id=?",
                     (*updates.values(), user["id"]))
    audit(user["id"], "profile.update", user["username"], None)
    return get_user_by_id(user["id"])


def list_users() -> list[dict]:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, username, role, status, created_at FROM users"
            " ORDER BY created_at").fetchall()
    return [_row_to_user(r) for r in rows]


def authenticate(username: str, password: str) -> dict | None:
    user = get_user(username.strip())
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return user


def set_user_status(actor: dict, user_id: str, status: str) -> dict:
    if status not in STATUSES:
        raise ValueError(f"Statut invalide (choix : {', '.join(STATUSES)})")
    target = get_user_by_id(user_id)
    if not target:
        raise ValueError("Utilisateur introuvable")
    if target["username"] == actor["username"] and status != "active":
        raise ValueError("Impossible de suspendre son propre compte")
    with _db() as conn:
        conn.execute("UPDATE users SET status = ? WHERE id = ?",
                     (status, user_id))
    audit(actor["id"], "user.status", user_id, f"{target['username']} → {status}")
    return get_user_by_id(user_id)


def change_password(username: str, old_password: str,
                    new_password: str) -> None:
    """Change le mot de passe après vérification de l'ancien."""
    if len(new_password) < 8:
        raise ValueError("Mot de passe trop court (min 8 caractères)")
    user = get_user(username)
    if not user or not verify_password(old_password, user["password_hash"]):
        raise ValueError("Mot de passe actuel incorrect")
    with _db() as conn:
        conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                     (hash_password(new_password), user["id"]))
    audit(user["id"], "user.password", username, "mot de passe modifié")


def set_user_role(actor: dict, user_id: str, role: str) -> dict:
    if role not in ROLES:
        raise ValueError(f"Rôle invalide (choix : {', '.join(ROLES)})")
    target = get_user_by_id(user_id)
    if not target:
        raise ValueError("Utilisateur introuvable")
    if target["username"] == actor["username"] and role != "admin":
        raise ValueError("Un admin ne peut pas retirer son propre rôle admin")
    with _db() as conn:
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
    audit(actor["id"], "user.role", user_id,
          f"{target['username']} → {role}")
    return get_user_by_id(user_id)


def audit(actor_id: str | None, action: str, target: str | None,
          detail: str | None = None) -> None:
    with _db() as conn:
        conn.execute(
            "INSERT INTO audit_log (actor_id, action, target, detail,"
            " created_at) VALUES (?, ?, ?, ?, ?)",
            (actor_id, action, target, detail, _now()))


def list_audit(limit: int = 200) -> list[dict]:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,)).fetchall()
    return [_row_to_user(r) for r in rows]


def create_token(username: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "iat": now,
        "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES),
        "type": "access",
    }
    return jwt.encode(payload, _secret(), algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> str | None:
    """Retourne le username si le token est valide, sinon None."""
    try:
        payload = jwt.decode(token, _secret(), algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None
    if payload.get("type") != "access":
        return None
    return payload.get("sub")


def bootstrap_admin() -> None:
    """Crée ou promeut le compte admin si AUTH_BOOTSTRAP_* sont définis."""
    user = os.getenv("AUTH_BOOTSTRAP_USER", "")
    password = os.getenv("AUTH_BOOTSTRAP_PASSWORD", "")
    if not (user and password):
        return
    existing = get_user(user)
    if existing is None:
        with _db() as conn:
            conn.execute(
                "INSERT INTO users (id, username, password_hash, role, status,"
                " created_at) VALUES (?, ?, ?, 'admin', 'active', ?)",
                (str(uuid.uuid4()), user, hash_password(password), _now()))
        print(f"[auth] compte bootstrap admin créé : {user}")
    elif existing["role"] != "admin" or existing["status"] != "active":
        with _db() as conn:
            conn.execute(
                "UPDATE users SET role='admin', status='active' WHERE id=?",
                (existing["id"],))
        print(f"[auth] compte bootstrap promu admin : {user}")
