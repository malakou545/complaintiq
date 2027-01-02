"""Tests des rôles et des permissions (étape 1)."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("AUTH_DB", str(_tmp / "roles_users.db"))
os.environ.setdefault("COMPLAINTS_DB", str(_tmp / "roles_complaints.db"))
os.environ.setdefault("JWT_SECRET", "test-secret-roles")
os.environ.setdefault("PREDICTIONS_DB", str(_tmp / "roles_pred.db"))

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _register(client, username, role, password="motdepasse123"):
    return client.post("/auth/register",
                       json={"username": username, "password": password,
                             "role": role})


def _login(client, username, password="motdepasse123"):
    r = client.post("/auth/login",
                    json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def users(client):
    out = {}
    for role in ("client", "agent", "manager", "ds"):
        r = _register(client, f"u_{role}", role)
        assert r.status_code == 200, r.text
        out[role] = r.json()
    return out


# ------------------------------------------------------------- inscription

def test_register_roles_status(client, users):
    assert users["client"]["status"] == "active"
    for role in ("agent", "manager", "ds"):
        assert users[role]["status"] == "pending", role
        assert users[role]["role"] == role


def test_register_admin_forbidden(client):
    r = _register(client, "wouldbe_admin", "admin")
    assert r.status_code == 400


def test_register_invalid_role(client):
    r = _register(client, "badrole", "superuser")
    assert r.status_code == 400


def test_login_returns_role_status(client, users):
    d = _login(client, "u_client")
    assert d["role"] == "client" and d["status"] == "active"
    d = _login(client, "u_agent")
    assert d["role"] == "agent" and d["status"] == "pending"


# ------------------------------------------------------------- /auth/me

def test_me_returns_fresh_role(client, users):
    token = users["manager"]["access_token"]
    r = client.get("/auth/me",
                   headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["role"] == "manager"
    assert r.json()["status"] == "pending"


# ------------------------------------------------------------- pending

def test_pending_blocked_from_protected_routes(client, users):
    token = users["agent"]["access_token"]
    h = {"Authorization": f"Bearer {token}"}
    assert client.get("/predictions", headers=h).status_code == 403
    assert client.post("/predict", json={"complaints": []},
                       headers=h).status_code == 403
    # mais /auth/me reste accessible pour afficher l'écran d'attente
    assert client.get("/auth/me", headers=h).status_code == 200


def test_client_active_cannot_use_ml_routes(client, users):
    """Le client n'a accès ni à /predict, /predictions ni /analyze."""
    token = users["client"]["access_token"]
    h = {"Authorization": f"Bearer {token}"}
    assert client.get("/predictions", headers=h).status_code == 403
    assert client.post("/predict", json={"complaints": []},
                       headers=h).status_code == 403


# ------------------------------------------------------------- admin

@pytest.fixture(scope="module")
def admin_token(client):
    # bootstrap : crée un admin directement en base
    from api import auth
    try:
        auth.create_user("root_admin", "rootpass123", role="client")
    except ValueError:
        pass
    # promotion manuelle (simule le bootstrap admin)
    u = auth.get_user("root_admin")
    with auth._db() as conn:
        conn.execute("UPDATE users SET role='admin', status='active'"
                     " WHERE id=?", (u["id"],))
    return _login(client, "root_admin", "rootpass123")["access_token"]


def _admin(client, admin_token):
    return {"Authorization": f"Bearer {admin_token}"}


def test_admin_endpoints_forbidden_for_non_admin(client, users):
    token = users["client"]["access_token"]
    h = {"Authorization": f"Bearer {token}"}
    assert client.get("/admin/users", headers=h).status_code == 403


def test_admin_list_users(client, admin_token, users):
    r = client.get("/admin/users", headers=_admin(client, admin_token))
    assert r.status_code == 200
    names = {u["username"] for u in r.json()["users"]}
    assert {"u_client", "u_agent", "u_manager", "u_ds", "root_admin"} <= names


def test_admin_approve_pending(client, admin_token, users):
    uid = next(u["id"] for u in client.get(
        "/admin/users", headers=_admin(client, admin_token)).json()["users"]
        if u["username"] == "u_agent")
    r = client.post(f"/admin/users/{uid}/status",
                    json={"status": "active"},
                    headers=_admin(client, admin_token))
    assert r.status_code == 200
    assert r.json()["status"] == "active"
    # l'agent peut maintenant accéder aux routes protégées
    token = users["agent"]["access_token"]
    h = {"Authorization": f"Bearer {token}"}
    assert client.get("/predictions", headers=h).status_code == 200


def test_admin_change_role(client, admin_token, users):
    uid = next(u["id"] for u in client.get(
        "/admin/users", headers=_admin(client, admin_token)).json()["users"]
        if u["username"] == "u_ds")
    r = client.post(f"/admin/users/{uid}/role", json={"role": "manager"},
                    headers=_admin(client, admin_token))
    assert r.status_code == 200
    assert r.json()["role"] == "manager"


def test_admin_cannot_demote_self(client, admin_token):
    me = client.get("/auth/me", headers=_admin(client, admin_token)).json()
    r = client.post(f"/admin/users/{me['id']}/role", json={"role": "client"},
                    headers=_admin(client, admin_token))
    assert r.status_code == 400


def test_admin_suspend_blocks_access(client, admin_token, users):
    uid = next(u["id"] for u in client.get(
        "/admin/users", headers=_admin(client, admin_token)).json()["users"]
        if u["username"] == "u_client")
    client.post(f"/admin/users/{uid}/status", json={"status": "suspended"},
                headers=_admin(client, admin_token))
    token = users["client"]["access_token"]
    h = {"Authorization": f"Bearer {token}"}
    assert client.get("/predictions", headers=h).status_code == 403
    # /auth/me reste accessible (statut remonté)
    assert client.get("/auth/me", headers=h).json()["status"] == "suspended"
    # remise en état pour les autres tests
    client.post(f"/admin/users/{uid}/status", json={"status": "active"},
                headers=_admin(client, admin_token))


def test_audit_log_records_admin_actions(client, admin_token):
    r = client.get("/admin/audit", headers=_admin(client, admin_token))
    assert r.status_code == 200
    actions = {e["action"] for e in r.json()["events"]}
    assert "user.status" in actions and "user.role" in actions


def test_change_password(client, users):
    token = users["client"]["access_token"]
    h = {"Authorization": f"Bearer {token}"}
    # mauvais ancien mot de passe → 400
    r = client.post("/auth/password", headers=h, json={
        "old_password": "mauvais", "new_password": "nouveaumdp123"})
    assert r.status_code == 400
    # bon → 200 puis login avec le nouveau
    r = client.post("/auth/password", headers=h, json={
        "old_password": "motdepasse123", "new_password": "nouveaumdp123"})
    assert r.status_code == 200
    d = _login(client, "u_client", "nouveaumdp123")
    assert d["username"] == "u_client"
    # remise à l'état initial pour les autres tests
    h2 = {"Authorization": f"Bearer {d['access_token']}"}
    client.post("/auth/password", headers=h2, json={
        "old_password": "nouveaumdp123", "new_password": "motdepasse123"})


def test_change_password_requires_auth(client):
    r = client.post("/auth/password", json={
        "old_password": "x" * 8, "new_password": "y" * 10})
    assert r.status_code == 401


def test_api_key_limited_to_ml_endpoints(client, monkeypatch):
    """X-API-Key = rôle 'api' : endpoints ML autorisés, tout le reste 403."""
    from api import main as api_main
    monkeypatch.setattr(api_main, "API_KEY", "test-machine-key")
    h = {"X-API-Key": "test-machine-key"}
    # autorisé : endpoints ML
    assert client.get("/predictions", headers=h).status_code == 200
    # refusé : admin, tickets, analytics, modèles, auth
    assert client.get("/admin/users", headers=h).status_code == 403
    assert client.get("/complaints/mine", headers=h).status_code == 403
    assert client.get("/analytics/dashboard", headers=h).status_code == 403
    assert client.get("/models/versions", headers=h).status_code == 403
    assert client.get("/auth/me", headers=h).status_code == 401
    # mauvaise clé → 401
    assert client.get("/predictions",
                      headers={"X-API-Key": "wrong"}).status_code == 401


def test_jwt_secret_required(monkeypatch):
    """Sans JWT_SECRET, signer un token lève une erreur — pas de repli."""
    from api import auth
    monkeypatch.setattr(auth, "JWT_SECRET", "")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        auth.create_token("nimporte")


def test_admin_audit_forbidden_for_client(client, users):
    token = users["client"]["access_token"]
    assert client.get("/admin/audit",
                      headers={"Authorization": f"Bearer {token}"}
                      ).status_code == 403


# ------------------------------------------------------------- migration

def test_existing_users_migrated_to_client_active(tmp_path):
    """Une base users.db d'avant la migration (sans role/status) est
    migrée : comptes existants → client/active, aucun compte perdu."""
    import sqlite3
    db = tmp_path / "old_users.db"
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE users (
        id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL, created_at TEXT NOT NULL)""")
    conn.execute("INSERT INTO users VALUES ('1','olduser','x','2024-01-01')")
    conn.commit()
    conn.close()

    from api import auth
    old_path = auth.DB_PATH
    auth.DB_PATH = db
    try:
        u = auth.get_user("olduser")
        assert u is not None
        assert u["role"] == "client" and u["status"] == "active"
    finally:
        auth.DB_PATH = old_path
