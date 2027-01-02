"""Tests de la page « Analyser un fichier CSV » — droits et vues par rôle."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("AUTH_DB", str(_tmp / "imp_users.db"))
os.environ.setdefault("COMPLAINTS_DB", str(_tmp / "imp_complaints.db"))
os.environ.setdefault("ATTACHMENTS_DIR", str(_tmp / "imp_attachments"))
os.environ.setdefault("JWT_SECRET", "test-secret-analyze")
os.environ.setdefault("PREDICTIONS_DB", str(_tmp / "imp_pred.db"))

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


def _hdr(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def actors(client):
    out = {}
    for name, role in (("imp_cli", "client"), ("imp_ag", "agent"),
                       ("imp_mgr", "manager"), ("imp_ds", "ds"),
                       ("imp_adm", "client")):
        r = client.post("/auth/register", json={
            "username": name, "password": "motdepasse123", "role": role})
        assert r.status_code == 200, r.text
        out[name] = r.json()
    # staff + admin : activation directe en base
    for name, role in (("imp_ag", "agent"), ("imp_mgr", "manager"),
                       ("imp_ds", "ds"), ("imp_adm", "admin")):
        u = auth.get_user(name)
        with auth._db() as conn:
            conn.execute("UPDATE users SET role=?, status='active'"
                         " WHERE id=?", (role, u["id"]))
    for name in ("imp_ag", "imp_mgr", "imp_ds", "imp_adm"):
        out[name] = _login(client, name)
    return out


def _login(client, username):
    r = client.post("/auth/login", json={
        "username": username, "password": "motdepasse123"})
    assert r.status_code == 200, r.text
    return r.json()


CSV = """Date,Produit,Problème,Entreprise,Texte de la réclamation
2025-11-03,Carte bancaire,Fraud,Banque A,"Prélèvement frauduleux de 450 € que je n'ai jamais effectué, je crains pour la sécurité de mon compte."
2025-11-04,Crédit immobilier,Billing dispute,Banque B,"Ma mensualité a été débitée deux fois ce mois-ci et la banque refuse le remboursement."
2025-11-05,Compte courant,Fees,Banque C,"Des frais de découvert de 45 € par jour s'appliquent depuis trois semaines sur mon compte."
2025-11-06,Virement,Transfer delay,Banque D,"J'ai envoyé un virement de 8 000 € il y a quinze jours et le destinataire n'a rien reçu."
2025-11-07,Recouvrement,Harassment,Banque E,"L'agence de recouvrement m'appelle huit fois par jour sur mon lieu de travail."
2025-11-08,Compte épargne,Funds availability,Banque F,"Mon épargne bloquée depuis huit mois ne m'a jamais été versée."
2025-11-09,Prêt,Payment processing,Banque G,"Le prélèvement de mon échéance a été rejeté à tort, des pénalités injustifiées ont été appliquées."
,Produit vide,,,
"""


@pytest.fixture(scope="module")
def csv_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("analyze") / "reclamations.csv"
    p.write_text(CSV, encoding="utf-8")
    return p


def _post(client, path, token, csv_file, **kw):
    with open(csv_file, "rb") as f:
        return client.post(path, headers=_hdr(token),
                           files={"file": ("reclamations.csv", f,
                                           "text/csv")}, **kw)


# ------------------------------------------------------------- droits

def test_client_and_admin_no_import(client, actors, csv_file):
    for key in ("imp_cli", "imp_adm"):
        r = _post(client, "/analyze", actors[key]["access_token"], csv_file)
        assert r.status_code == 403, (key, r.status_code)
        r = _post(client, "/analyze/report.pdf",
                  actors[key]["access_token"], csv_file)
        assert r.status_code == 403, (key, r.status_code)


def test_agent_view_priority_list(client, actors, csv_file):
    r = _post(client, "/analyze", actors["imp_ag"]["access_token"], csv_file)
    assert r.status_code == 200, r.text
    d = r.json()
    assert "priority" in d and "summary" not in d and "quality" not in d
    assert d["n_rows"] == 7 and d["n_rejected"] == 1
    urg = [row["urgency"] for row in d["priority"]]
    order = {"high": 3, "medium": 2, "low": 1}
    scores = [order.get(u, 0) for u in urg]
    assert scores == sorted(scores, reverse=True)
    assert all("urgency_reasons" in row for row in d["priority"])
    assert "model_loaded" in d


def test_manager_view_aggregates_and_pdf(client, actors, csv_file):
    r = _post(client, "/analyze", actors["imp_mgr"]["access_token"],
              csv_file)
    assert r.status_code == 200, r.text
    d = r.json()
    assert "summary" in d and "themes" in d and "actions" in d
    assert "priority" not in d and "quality" not in d
    assert len(d["actions"]) <= 3 and d["actions"]
    assert d["summary"]["by_category"] and d["summary"]["by_urgency"]
    # PDF : manager uniquement
    r = _post(client, "/analyze/report.pdf",
              actors["imp_mgr"]["access_token"], csv_file)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-"


def test_ds_view_no_raw_text(client, actors, csv_file):
    r = _post(client, "/analyze", actors["imp_ds"]["access_token"],
              csv_file)
    assert r.status_code == 200, r.text
    d = r.json()
    assert "quality" in d and "drift" in d
    assert "priority" not in d and "summary" not in d
    # aucun texte brut : ni rows ni clean_text ni text dans la réponse
    assert "rows" not in d and "clean_text" not in str(d["quality"])
    assert "text" not in str(d["drift"])


def test_agent_and_ds_cannot_export_pdf(client, actors, csv_file):
    for key in ("imp_ag", "imp_ds"):
        r = _post(client, "/analyze/report.pdf",
                  actors[key]["access_token"], csv_file)
        assert r.status_code == 403, (key, r.status_code)


def test_rejected_rows_reported(client, actors, csv_file):
    r = _post(client, "/analyze", actors["imp_mgr"]["access_token"],
              csv_file)
    d = r.json()
    assert d["n_rejected"] == 1
    assert d["rejected"][0]["reason"] == "texte vide"


def test_demo_csv_download(client):
    r = client.get("/samples/demo_reclamations.csv")
    assert r.status_code == 200
    assert "Texte de la réclamation" in r.text
    assert "frauduleux" in r.text
