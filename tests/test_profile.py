"""Tests du profil client et du durcissement des droits (client ≠ staff)."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("AUTH_DB", str(_tmp / "p_users.db"))
os.environ.setdefault("COMPLAINTS_DB", str(_tmp / "p_complaints.db"))
os.environ.setdefault("ATTACHMENTS_DIR", str(_tmp / "p_attachments"))
os.environ.setdefault("JWT_SECRET", "test-secret-profile")
os.environ.setdefault("PREDICTIONS_DB", str(_tmp / "p_pred.db"))

from api import auth
from api import db as store
from api.main import app


@pytest.fixture(scope="module", autouse=True)
def _patch_db():
    old_db, old_att = store.DB_PATH, store.ATTACHMENTS_DIR
    store.DB_PATH = Path(os.environ["COMPLAINTS_DB"])
    store.ATTACHMENTS_DIR = Path(os.environ["ATTACHMENTS_DIR"])
    store.init_db()
    yield
    store.DB_PATH, store.ATTACHMENTS_DIR = old_db, old_att


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _register(c, username, role):
    r = c.post("/auth/register",
               json={"username": username, "password": "motdepasse123",
                     "role": role})
    assert r.status_code == 200, r.text
    return r.json()


def _login(c, username):
    r = c.post("/auth/login",
               json={"username": username, "password": "motdepasse123"})
    assert r.status_code == 200, r.text
    return r.json()


def _hdr(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def actors(client):
    out = {}
    out["client"] = _register(client, "pf_cli", "client")
    out["agent"] = _register(client, "pf_ag", "agent")
    out["manager"] = _register(client, "pf_mgr", "manager")
    out["admin"] = _register(client, "pf_adm", "client")
    for name, role in (("pf_ag", "agent"), ("pf_mgr", "manager"),
                       ("pf_adm", "admin")):
        u = auth.get_user(name)
        with auth._db() as conn:
            conn.execute("UPDATE users SET role=?, status='active'"
                         " WHERE id=?", (role, u["id"]))
    out["agent"] = _login(client, "pf_ag")
    out["manager"] = _login(client, "pf_mgr")
    out["admin"] = _login(client, "pf_adm")
    # une réclamation du client pour les tests de visibilité
    hc = _hdr(out["client"]["access_token"])
    r = client.post("/complaints", headers=hc, data={
        "subject": "Test profil", "text": "réclamation de test"})
    assert r.status_code == 200, r.text
    out["complaint_id"] = r.json()["id"]
    return out


# ------------------------------------------------------------- profil

def test_profile_initialy_incomplete(client, actors):
    hc = _hdr(actors["client"]["access_token"])
    me = client.get("/auth/me", headers=hc).json()
    assert me["profile_complete"] is False
    d = client.get("/profile", headers=hc).json()
    assert d["complete"] is False
    assert d["why"]  # la raison de la demande est affichée


def test_profile_validation(client, actors):
    hc = _hdr(actors["client"]["access_token"])
    r = client.put("/profile", headers=hc, json={
        "first_name": "Awa", "last_name": "Diallo",
        "email": "pas-un-email", "phone": "06 12 34 56 78",
        "city": "Dakar"})
    assert r.status_code == 400
    r = client.put("/profile", headers=hc, json={
        "first_name": "Awa", "last_name": "Diallo",
        "email": "awa@example.sn", "phone": "06 12 34 56 78",
        "city": "Dakar", "client_ref": "CLI-42"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["complete"] is True
    assert d["profile"]["client_ref"] == "CLI-42"
    # persistance
    d2 = client.get("/profile", headers=hc).json()
    assert d2["profile"]["email"] == "awa@example.sn"
    assert client.get("/auth/me", headers=hc).json()[
        "profile_complete"] is True


def test_profile_never_in_public_user(client, actors):
    """Les champs PII du profil ne fuient pas dans /auth/me ni /admin/users."""
    hc = _hdr(actors["client"]["access_token"])
    me = client.get("/auth/me", headers=hc).json()
    for k in ("first_name", "last_name", "email", "phone", "city"):
        assert k not in me or me[k] is None
    had = _hdr(actors["admin"]["access_token"])
    users = client.get("/admin/users", headers=had).json()["users"]
    pf = next(u for u in users if u["username"] == "pf_cli")
    assert "email" not in pf and "phone" not in pf


# ------------------------------------------------- visibilité staff

def test_client_profile_visible_agent_admin_not_manager(client, actors):
    cid = actors["complaint_id"]
    ha = _hdr(actors["agent"]["access_token"])
    d = client.get(f"/complaints/{cid}", headers=ha).json()
    cp = d["complaint"].get("client_profile")
    assert cp and cp["first_name"] == "Awa" and cp["email"] == "awa@example.sn"
    had = _hdr(actors["admin"]["access_token"])
    d = client.get(f"/complaints/{cid}", headers=had).json()
    assert d["complaint"].get("client_profile", {}).get("first_name") == "Awa"
    # manager : ticket visible mais PAS le profil client
    hm = _hdr(actors["manager"]["access_token"])
    d = client.get(f"/complaints/{cid}", headers=hm).json()
    assert d["complaint"].get("client_profile") is None
    # le client propriétaire ne reçoit pas client_profile (ses données
    # restent accessibles via /profile uniquement)
    hc = _hdr(actors["client"]["access_token"])
    d = client.get(f"/complaints/{cid}", headers=hc).json()
    assert d["complaint"].get("client_profile") is None


# ------------------------------------------------- durcissement client

def test_client_blocked_from_ml_and_staff_routes(client, actors):
    hc = _hdr(actors["client"]["access_token"])
    cid = actors["complaint_id"]
    assert client.get("/predictions", headers=hc).status_code == 403
    assert client.post("/predict", json={"complaints": []},
                       headers=hc).status_code == 403
    assert client.post("/analyze", headers=hc).status_code == 403
    assert client.get("/models/versions", headers=hc).status_code == 403
    assert client.get("/models/drift", headers=hc).status_code == 403
    assert client.get("/analytics/dashboard", headers=hc).status_code == 403
    # explication : même sur SA réclamation → 403 (urgence/score = staff)
    assert client.get(f"/complaints/{cid}/explanation",
                      headers=hc).status_code == 403
    assert client.post(f"/complaints/{cid}/draft", headers=hc,
                       ).status_code == 403


def test_client_payload_hides_scoring_and_drafts(client, actors,
                                                 monkeypatch):
    hc = _hdr(actors["client"]["access_token"])
    cid = actors["complaint_id"]
    # brouillon staff sur la réclamation (LLM mocké : pas de clé en CI)
    from src import recommend
    monkeypatch.setattr(recommend, "generate_draft_reply",
                        lambda *a, **k: "Brouillon de réponse.")
    ha = _hdr(actors["agent"]["access_token"])
    r = client.post(f"/complaints/{cid}/draft", headers=ha)
    assert r.status_code == 200, r.text
    d = client.get(f"/complaints/{cid}", headers=hc).json()
    c = d["complaint"]
    assert c["urgency"] is None and c["urgency_score"] is None
    assert c["urgency_reasons"] is None
    assert c["category_confidence"] is None
    assert all(not m.get("is_draft") for m in d["messages"])
    # l'agent, lui, voit tout
    d = client.get(f"/complaints/{cid}", headers=ha).json()
    assert d["complaint"]["urgency"] is not None
    assert any(m.get("is_draft") for m in d["messages"])
