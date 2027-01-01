"""Authentification JWT + gestion des utilisateurs (SQLite).

- Mots de passe hashés avec bcrypt.
- Tokens JWT signés (HS256) avec expiration configurable.
- Secret via env ``JWT_SECRET`` ; en dev, repli sur une valeur par défaut
  avec avertissement (à changer en production).
- Bootstrap optionnel : ``AUTH_BOOTSTRAP_USER`` / ``AUTH_BOOTSTRAP_PASSWORD``
  crée un premier compte au démarrage s'il n'existe pas.
"""

from __future__ import annotations

import os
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
    return conn


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:
        return False


def create_user(username: str, password: str) -> dict:
    """Crée un utilisateur ; lève ValueError si username invalide ou pris."""
    username = username.strip()
    if not (3 <= len(username) <= 32) or not username.replace("_", "").isalnum():
        raise ValueError("Username invalide (3-32 chars, alphanum + _)")
    if len(password) < 8:
        raise ValueError("Mot de passe trop court (min 8 caractères)")
    with _db() as conn:
        try:
            conn.execute(
                "INSERT INTO users (id, username, password_hash, created_at) "
                "VALUES (?, ?, ?, ?)",
                (str(uuid.uuid4()), username, hash_password(password),
                 datetime.now(timezone.utc).isoformat()))
        except sqlite3.IntegrityError:
            raise ValueError("Ce nom d'utilisateur est déjà pris") from None
    return {"username": username}


def get_user(username: str) -> dict | None:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def authenticate(username: str, password: str) -> dict | None:
    user = get_user(username.strip())
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return user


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
    """Crée le compte admin initial si AUTH_BOOTSTRAP_* sont définis."""
    user = os.getenv("AUTH_BOOTSTRAP_USER", "")
    password = os.getenv("AUTH_BOOTSTRAP_PASSWORD", "")
    if user and password and get_user(user) is None:
        create_user(user, password)
        print(f"[auth] compte bootstrap créé : {user}")
