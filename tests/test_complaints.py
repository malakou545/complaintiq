"""Tests du parcours réclamations : dépôt client, file agent, droits."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("AUTH_DB", str(_tmp / "c_users.db"))
os.environ.setdefault("COMPLAINTS_DB", str(_tmp / "c_complaints.db"))
os.environ.setdefault("ATTACHMENTS_DIR", str(_tmp / "c_attachments"))
os.environ.setdefault("JWT_SECRET", "test-secret-complaints")
os.environ.setdefault("PREDICTIONS_DB", str(_tmp / "c_pred.db"))

from api import auth
from api import db as store
from api.main import app


@pytest.fixture(scope="module", autouse=True)
def _patch_db():
    """Isole la base réclamations peu importe l'ordre d'import."""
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


def _register(c, username, role, password="motdepasse123"):
    r = c.post("/auth/register",
               json={"username": username, "password": password,
                     "role": role})
    assert r.status_code == 200, r.text
    return r.json()


def _login(c, username, password="motdepasse123"):
    r = c.post("/auth/login",
               json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


def _hdr(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def actors(client):
    out = {}
    out["client"] = _register(client, "cli_main", "client")
    out["other"] = _register(client, "cli_other", "client")
    out["agent"] = _register(client, "ag_main", "agent")  # pending
    out["admin"] = _register(client, "adm_main", "client")
    # promeut agent + admin directement en base (comme le ferait un admin)
    for name, role in (("ag_main", "agent"), ("adm_main", "admin")):
        u = auth.get_user(name)
        with auth._db() as conn:
            conn.execute("UPDATE users SET role=?, status='active'"
                         " WHERE id=?", (role, u["id"]))
    # tokens frais avec les nouveaux rôles
    out["agent"] = _login(client, "ag_main")
    out["admin"] = _login(client, "adm_main")
    return out


# ------------------------------------------------------------- dépôt client

def test_client_submit_complaint(client, actors):
    h = _hdr(actors["client"]["access_token"])
    r = client.post("/complaints", headers=h, data={
        "subject": "Prélèvement frauduleux",
        "text": "On m'a prélevé 450$ sans autorisation hier. "
                "Je veux un remboursement immédiat sinon j'appelle la police."})
    assert r.status_code == 200, r.text
    c = r.json()
    assert c["tracking"].startswith("CIQ-")
    assert c["status"] == "new"
    # le client ne voit ni urgence ni score (réservé au staff)
    assert c["urgency"] is None and c["urgency_score"] is None
    assert "category" in c  # None si aucun modèle chargé (CI sans models/)
    actors["complaint_id"] = c["id"]


def test_client_list_own_only(client, actors):
    h = _hdr(actors["client"]["access_token"])
    d = client.get("/complaints/mine", headers=h).json()
    ids = {c["id"] for c in d["complaints"]}
    assert actors["complaint_id"] in ids
    # l'autre client ne voit rien
    h2 = _hdr(actors["other"]["access_token"])
    d2 = client.get("/complaints/mine", headers=h2).json()
    assert actors["complaint_id"] not in {c["id"] for c in d2["complaints"]}


def test_other_client_cannot_view(client, actors):
    cid = actors["complaint_id"]
    h2 = _hdr(actors["other"]["access_token"])
    assert client.get(f"/complaints/{cid}", headers=h2).status_code == 403
    assert client.get("/complaints", headers=h2).status_code == 403


# ------------------------------------------------------------- file agent

def test_agent_queue_sorted_by_urgency(client, actors):
    # deux tickets : un urgent, un calme
    hc = _hdr(actors["client"]["access_token"])
    client.post("/complaints", headers=hc, data={
        "subject": "Question simple",
        "text": "Bonjour, quelle est la procédure pour changer d'adresse ?"})
    client.post("/complaints", headers=hc, data={
        "subject": "Urgence absolute",
        "text": "FRAUDE : 50000$ volés, je me sens en danger de mort, "
                "appelez la police immédiatement"})
    h = _hdr(actors["agent"]["access_token"])
    d = client.get("/complaints", headers=h).json()
    urg = [c["urgency"] for c in d["complaints"]]
    # high d'abord
    assert urg[0] == "high"
    actors["urgent_id"] = d["complaints"][0]["id"]


def test_agent_detail_and_reply(client, actors):
    cid = actors["complaint_id"]
    h = _hdr(actors["agent"]["access_token"])
    d = client.get(f"/complaints/{cid}", headers=h).json()
    assert d["viewer_role"] == "agent"
    assert d["complaint"]["owner"] == "cli_main"
    # réponse agent
    r = client.post(f"/complaints/{cid}/messages", headers=h,
                    json={"body": "Nous ouvrons une enquête, remboursement sous 5 jours."})
    assert r.status_code == 200
    actors["agent_msg_id"] = r.json()["message"]["id"]
    # changement de statut
    r = client.post(f"/complaints/{cid}/status", headers=h,
                    json={"status": "in_progress", "note": "Enquête ouverte"})
    assert r.status_code == 200
    assert r.json()["status"] == "in_progress"


def test_client_sees_reply_and_events(client, actors):
    cid = actors["complaint_id"]
    h = _hdr(actors["client"]["access_token"])
    d = client.get(f"/complaints/{cid}", headers=h).json()
    bodies = [m["body"] for m in d["messages"]]
    assert any("enquête" in b for b in bodies)
    statuses = [e["to_status"] for e in d["events"]]
    assert "in_progress" in statuses
    # le client peut répondre
    r = client.post(f"/complaints/{cid}/messages", headers=h,
                    json={"body": "Merci, j'attends de vos nouvelles."})
    assert r.status_code == 200


# ------------------------------------------------------------- correction + escalade

def test_agent_category_correction(client, actors):
    cid = actors["complaint_id"]
    h = _hdr(actors["agent"]["access_token"])
    r = client.post(f"/complaints/{cid}/category", headers=h,
                    json={"category": "Fraud and Scams"})
    assert r.status_code == 200
    assert r.json()["category"] == "Fraud and Scams"
    # enregistré dans category_corrections
    with store._db() as conn:
        row = conn.execute(
            "SELECT * FROM category_corrections WHERE complaint_id=?",
            (cid,)).fetchone()
    assert row is not None


def test_agent_escalate(client, actors):
    cid = actors["urgent_id"]
    h = _hdr(actors["agent"]["access_token"])
    r = client.post(f"/complaints/{cid}/escalate", headers=h,
                    json={"reason": "Montant très élevé + détresse client"})
    assert r.status_code == 200
    assert r.json()["escalated"] is True


def test_client_cannot_agent_actions(client, actors):
    cid = actors["complaint_id"]
    h = _hdr(actors["client"]["access_token"])
    assert client.post(f"/complaints/{cid}/status", headers=h,
                       json={"status": "resolved"}).status_code == 403
    assert client.post(f"/complaints/{cid}/escalate", headers=h,
                       json={"reason": "test"}).status_code == 403
    assert client.post(f"/complaints/{cid}/category", headers=h,
                       json={"category": "X"}).status_code == 403


# ------------------------------------------------------------- notation

def test_rating_flow(client, actors):
    cid = actors["complaint_id"]
    hc = _hdr(actors["client"]["access_token"])
    ha = _hdr(actors["agent"]["access_token"])
    # pas encore résolu → 400
    r = client.post(f"/complaints/{cid}/rating", headers=hc, json={
        "message_id": actors["agent_msg_id"], "rating": 5})
    assert r.status_code == 400
    # agent résout
    client.post(f"/complaints/{cid}/status", headers=ha,
                json={"status": "resolved"})
    # client note la réponse agent
    r = client.post(f"/complaints/{cid}/rating", headers=hc, json={
        "message_id": actors["agent_msg_id"], "rating": 5,
        "feedback": "Rapide et clair"})
    assert r.status_code == 200, r.text
    assert r.json()["message"]["client_rating"] == 5
    # double notation refusée
    r = client.post(f"/complaints/{cid}/rating", headers=hc, json={
        "message_id": actors["agent_msg_id"], "rating": 1})
    assert r.status_code == 400
    # un autre client ne peut pas noter
    h2 = _hdr(actors["other"]["access_token"])
    r = client.post(f"/complaints/{cid}/rating", headers=h2, json={
        "message_id": actors["agent_msg_id"], "rating": 5})
    assert r.status_code == 404


# ------------------------------------------------------------- PJ

def test_attachment_upload_download_rights(client, actors):
    hc = _hdr(actors["client"]["access_token"])
    with open("tests/data_dummy.txt", "w") as f:
        f.write("preuve de débit")
    try:
        with open("tests/data_dummy.txt", "rb") as f:
            r = client.post("/complaints", headers=hc, data={
                "subject": "Avec PJ", "text": "Voici ma preuve jointe."},
                files={"file": ("preuve.txt", f.read(), "text/plain")})
        assert r.status_code == 200, r.text
        cid = r.json()["id"]
        assert r.json()["has_attachment"] is True
        # propriétaire télécharge
        r = client.get(f"/complaints/{cid}/attachment", headers=hc)
        assert r.status_code == 200 and b"preuve" in r.content
        # agent aussi
        ha = _hdr(actors["agent"]["access_token"])
        assert client.get(f"/complaints/{cid}/attachment",
                          headers=ha).status_code == 200
        # autre client → 403
        h2 = _hdr(actors["other"]["access_token"])
        assert client.get(f"/complaints/{cid}/attachment",
                          headers=h2).status_code == 403
        # extension interdite
        r = client.post("/complaints", headers=hc, data={
            "subject": "Mauvaise ext", "text": "test"},
            files={"file": ("virus.exe", b"MZ", "application/octet-stream")})
        assert r.status_code == 400
    finally:
        Path("tests/data_dummy.txt").unlink(missing_ok=True)


# ------------------------------------------------------------- étape 3 : explication + brouillon

def test_explanation_endpoint(client, actors):
    cid = actors["complaint_id"]
    hc = _hdr(actors["client"]["access_token"])
    # le client ne voit ni urgence ni score → explication staff uniquement
    assert client.get(f"/complaints/{cid}/explanation",
                      headers=hc).status_code == 403
    # agent → 200
    ha = _hdr(actors["agent"]["access_token"])
    r = client.get(f"/complaints/{cid}/explanation", headers=ha)
    assert r.status_code == 200, r.text
    d = r.json()
    assert "category" in d and "urgency" in d
    assert isinstance(d["urgency_reasons"], list)
    assert "top_words" in d
    # chaque mot a word + weight
    for w in d["top_words"]:
        assert "word" in w and "weight" in w
    # autre client → 403
    h2 = _hdr(actors["other"]["access_token"])
    assert client.get(f"/complaints/{cid}/explanation",
                      headers=h2).status_code == 403


def test_draft_reply_llm(client, actors, monkeypatch):
    from src import recommend
    monkeypatch.setattr(recommend, "generate_draft_reply",
                        lambda *a, **k: "Bonjour, nous avons bien reçu "
                                       "votre réclamation et revenons vers vous.")
    cid = actors["complaint_id"]
    ha = _hdr(actors["agent"]["access_token"])
    r = client.post(f"/complaints/{cid}/draft", headers=ha)
    assert r.status_code == 200, r.text
    msg = r.json()["message"]
    assert msg["is_draft"]
    assert "réclamation" in msg["body"]
    # le client ne peut pas générer de brouillon
    hc = _hdr(actors["client"]["access_token"])
    assert client.post(f"/complaints/{cid}/draft", headers=hc).status_code == 403
    # un brouillon n'est pas notifiable par le client
    r = client.post(f"/complaints/{cid}/rating", headers=hc, json={
        "message_id": msg["id"], "rating": 5})
    assert r.status_code == 400


def test_draft_reply_no_llm_key(client, actors, monkeypatch):
    """Sans clé LLM → 503 explicite."""
    from src import recommend
    def _boom(*a, **k):
        raise RuntimeError("Aucune clé LLM configurée.")
    monkeypatch.setattr(recommend, "generate_draft_reply", _boom)
    # réclamation non close : urgent_id est 'new'
    ha = _hdr(actors["agent"]["access_token"])
    r = client.post(f"/complaints/{actors['urgent_id']}/draft", headers=ha)
    assert r.status_code == 503


def test_validation_limits(client, actors):
    h = _hdr(actors["client"]["access_token"])
    r = client.post("/complaints", headers=h, data={
        "subject": "", "text": "du texte"})
    assert r.status_code in (400, 422)
    r = client.post("/complaints", headers=h, data={
        "subject": "ok", "text": "x" * 20001})
    assert r.status_code in (400, 422)
