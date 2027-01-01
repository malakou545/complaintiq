"""Tests du tableau de bord Manager (étape 4) : droits + agrégats + PDF."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("AUTH_DB", str(_tmp / "a_users.db"))
os.environ.setdefault("COMPLAINTS_DB", str(_tmp / "a_complaints.db"))
os.environ.setdefault("ATTACHMENTS_DIR", str(_tmp / "a_attachments"))
os.environ.setdefault("JWT_SECRET", "test-secret-analytics")
os.environ.setdefault("PREDICTIONS_DB", str(_tmp / "a_pred.db"))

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


@pytest.fixture(scope="module")
def actors(client):
    out = {}
    out["client"] = _register(client, "an_cli", "client")
    out["agent"] = _register(client, "an_ag", "agent")
    out["manager"] = _register(client, "an_mgr", "manager")
    out["ds"] = _register(client, "an_ds", "ds")
    out["admin"] = _register(client, "an_adm", "client")
    for name, role in (("an_ag", "agent"), ("an_mgr", "manager"),
                       ("an_ds", "ds"), ("an_adm", "admin")):
        u = auth.get_user(name)
        with auth._db() as conn:
            conn.execute("UPDATE users SET role=?, status='active'"
                         " WHERE id=?", (role, u["id"]))
    for k in ("agent", "manager", "ds", "admin"):
        out[k] = _login(client, "an_" + {"agent": "ag", "manager": "mgr",
                                       "ds": "ds", "admin": "adm"}[k])
    return out


def _hdr(t):
    return {"Authorization": f"Bearer {t}"}


def _seed(client, actors):
    """Quelques réclamations + cycle de vie + notation."""
    hc = _hdr(actors["client"]["access_token"])
    ha = _hdr(actors["agent"]["access_token"])
    ids = []
    for i, txt in enumerate([
            "Prélèvement frauduleux de 450$ sur ma carte, remboursement urgent",
            "Question sur les horaires d'ouverture de l'agence",
            "Produit défectueux reçu, retour sous 30 jours"]):
        r = client.post("/complaints", headers=hc, data={
            "subject": f"Sujet {i}", "text": txt})
        assert r.status_code == 200, r.text
        ids.append(r.json()["id"])
    # agent traite le 1er : en cours → résolu + réponse notée
    client.post(f"/complaints/{ids[0]}/status", headers=ha,
                json={"status": "in_progress"})
    r = client.post(f"/complaints/{ids[0]}/messages", headers=ha,
                    json={"body": "Nous avons ouvert une enquête."})
    mid = r.json()["message"]["id"]
    client.post(f"/complaints/{ids[0]}/status", headers=ha,
                json={"status": "resolved"})
    client.post(f"/complaints/{ids[0]}/rating", headers=hc,
                json={"message_id": mid, "rating": 4})
    return ids


def test_dashboard_permissions(client, actors):
    seed = _seed(client, actors)
    actors["seed_ids"] = seed
    hm = _hdr(actors["manager"]["access_token"])
    r = client.get("/analytics/dashboard?days=30", headers=hm)
    assert r.status_code == 200, r.text
    d = r.json()
    # KPI présents
    for key in ("total", "open", "resolved", "escalated",
                "avg_resolution_hours", "avg_rating", "ratings_count"):
        assert key in d["kpis"], key
    assert d["kpis"]["total"] >= 3
    assert d["kpis"]["resolved"] >= 1
    assert d["kpis"]["avg_rating"] == 4.0
    # séries + répartitions
    assert isinstance(d["series"], list)
    assert any(c["category"] for c in d["by_category"])
    assert {u["urgency"] for u in d["by_urgency"]}
    assert isinstance(d["themes"], list)
    # aucune donnée personnelle : pas de texte dans la réponse
    blob = str(d)
    assert "Prélèvement frauduleux" not in blob
    assert "Question sur les horaires" not in blob
    # client / agent → 403, ds → 403 (page dédiée), admin → 200
    hc = _hdr(actors["client"]["access_token"])
    ha = _hdr(actors["agent"]["access_token"])
    hd = _hdr(actors["ds"]["access_token"])
    assert client.get("/analytics/dashboard", headers=hc).status_code == 403
    assert client.get("/analytics/dashboard", headers=ha).status_code == 403
    assert client.get("/analytics/dashboard", headers=hd).status_code == 403
    had = _hdr(actors["admin"]["access_token"])
    assert client.get("/analytics/dashboard", headers=had).status_code == 200


def test_dashboard_period_filter(client, actors):
    hm = _hdr(actors["manager"]["access_token"])
    d_all = client.get("/analytics/dashboard?days=0", headers=hm).json()
    d_1 = client.get("/analytics/dashboard?days=1", headers=hm).json()
    assert d_all["kpis"]["total"] >= d_1["kpis"]["total"]
    # jours aberrants bornés
    assert client.get("/analytics/dashboard?days=9999",
                      headers=hm).status_code == 200


def test_recommendations_endpoint(client, actors):
    hm = _hdr(actors["manager"]["access_token"])
    r = client.get("/analytics/recommendations?days=30", headers=hm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert "available" in d
    # sans clé LLM → available False proprement (pas de crash)
    hc = _hdr(actors["client"]["access_token"])
    assert client.get("/analytics/recommendations",
                      headers=hc).status_code == 403


def test_pdf_export(client, actors):
    hm = _hdr(actors["manager"]["access_token"])
    r = client.get("/analytics/report.pdf?days=30", headers=hm)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-"
    assert len(r.content) > 1000
    # client → 403
    hc = _hdr(actors["client"]["access_token"])
    assert client.get("/analytics/report.pdf", headers=hc).status_code == 403
