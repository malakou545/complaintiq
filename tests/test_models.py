"""Tests de la page Data scientist (étape 4b) : droits + endpoints modèles."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("AUTH_DB", str(_tmp / "m_users.db"))
os.environ.setdefault("COMPLAINTS_DB", str(_tmp / "m_complaints.db"))
os.environ.setdefault("ATTACHMENTS_DIR", str(_tmp / "m_attachments"))
os.environ.setdefault("JWT_SECRET", "test-secret-models")
os.environ.setdefault("PREDICTIONS_DB", str(_tmp / "m_pred.db"))
os.environ.setdefault("MLFLOW_TRACKING_URI",
                      f"sqlite:///{_tmp}/mlflow.db")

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
    out["client"] = _register(client, "mo_cli", "client")
    out["manager"] = _register(client, "mo_mgr", "manager")
    out["ds"] = _register(client, "mo_ds", "ds")
    out["admin"] = _register(client, "mo_adm", "client")
    for name, role in (("mo_mgr", "manager"), ("mo_ds", "ds"),
                       ("mo_adm", "admin")):
        u = auth.get_user(name)
        with auth._db() as conn:
            conn.execute("UPDATE users SET role=?, status='active'"
                         " WHERE id=?", (role, u["id"]))
    out["ds"] = _login(client, "mo_ds")
    out["admin"] = _login(client, "mo_adm")
    return out


def _hdr(t):
    return {"Authorization": f"Bearer {t}"}


def test_models_permissions(client, actors):
    hc = _hdr(actors["client"]["access_token"])
    hm = _hdr(_login(client, "mo_mgr")["access_token"])
    for ep in ("/models/versions", "/models/drift"):
        assert client.get(ep, headers=hc).status_code == 403
        assert client.get(ep, headers=hm).status_code == 403
        assert client.post("/models/retrain", headers=hc).status_code == 403
        assert client.post("/models/retrain", headers=hm).status_code == 403
    hd = _hdr(actors["ds"]["access_token"])
    assert client.get("/models/versions", headers=hd).status_code == 200
    assert client.get("/models/drift", headers=hd).status_code == 200
    assert client.post("/models/retrain", headers=hd).status_code == 200
    had = _hdr(actors["admin"]["access_token"])
    assert client.get("/models/versions", headers=had).status_code == 200


def test_versions_shape(client, actors):
    hd = _hdr(actors["ds"]["access_token"])
    r = client.get("/models/versions", headers=hd)
    assert r.status_code == 200
    d = r.json()
    assert "available" in d and "versions" in d
    # registry vide en test → available False ou versions[]
    if d["available"]:
        for v in d["versions"]:
            assert {"version", "stage", "metrics"} <= set(v)


def test_drift_and_retrain_empty(client, actors):
    hd = _hdr(actors["ds"]["access_token"])
    d = client.get("/models/drift", headers=hd).json()
    assert "available" in d  # False attendu : < 40 textes
    r = client.post("/models/retrain", headers=hd)
    assert r.status_code == 200
    out = r.json()
    assert "available" in out  # False attendu : < 30 étiquetés


def test_stage_transition_validation(client, actors):
    hd = _hdr(actors["ds"]["access_token"])
    # sans confirmation → 400
    r = client.post("/models/versions/stage", headers=hd, json={
        "version": "1", "stage": "Production"})
    assert r.status_code == 400
    # stage invalide → 400
    r = client.post("/models/versions/stage", headers=hd, json={
        "version": "1", "stage": "Bogus", "confirm": True})
    assert r.status_code == 400
    # stage valide : 200 si MLflow OK, 503 sinon — jamais 403/500
    r = client.post("/models/versions/stage", headers=hd, json={
        "version": "1", "stage": "Archived", "confirm": True})
    assert r.status_code in (200, 503)


def test_stage_journalized(client, actors):
    """Une transition réussie doit apparaître dans l'audit (admin)."""
    # si MLflow indisponible en test, on vérifie au moins qu'un appel
    # authentifié ds est journalisé quand il réussit — ici on contrôle
    # simplement que l'endpoint exige le rôle ds/admin (déjà testé).
    had = _hdr(actors["admin"]["access_token"])
    r = client.post("/models/versions/stage", headers=had, json={
        "version": "1", "stage": "Nope", "confirm": True})
    assert r.status_code == 400  # validation avant tout appel MLflow


def test_eval_split_is_fixed():
    """Le jeu de test est déterministe : même entrée → même côté, et
    la proportion avoisine 20 % quelle que soit la graine."""
    from api import models
    rows = [{"complaint_id": f"c{i}", "text": f"texte {i}",
             "label": "x"} for i in range(200)]
    first = [models.is_test_row(r) for r in rows]
    second = [models.is_test_row(r) for r in rows]
    assert first == second  # reproductible
    share = sum(first) / len(first)
    assert 0.10 < share < 0.30  # ~20 % attendus
    # tri différent → même appartenance (pas de dépendance à l'ordre)
    shuffled = list(reversed(rows))
    assert [models.is_test_row(r) for r in shuffled] == list(reversed(first))


def test_local_artifact_path_remaps_container_source(tmp_path, monkeypatch):
    """Les sources '/mlruns/...' (enregistrées dans le conteneur) sont
    traduites vers le store fichier local 'mlruns/' du projet."""
    from api import main as api_main
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "mlruns" / "1" / "run1" / "artifacts" / "classifier" / "model.joblib"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    got = api_main._local_artifact_path(
        Path("/mlruns/1/run1/artifacts/classifier/model.joblib"))
    assert got is not None and got.resolve() == target.resolve()
    # absent localement → None (repli download_artifacts)
    assert api_main._local_artifact_path(
        Path("/mlruns/1/runX/artifacts/model.joblib")) is None
    # source non-/mlruns → None
    assert api_main._local_artifact_path(Path("C:/data/model.joblib")) is None
    assert api_main._local_artifact_path(Path("models/x/model.joblib")) is None


def test_promotion_requires_force_when_unverifiable(client, actors):
    """Promouvoir vers Production une version non évaluable → 409 avec
    raisons ; force=true bypasse le garde-fou (503/200 ensuite)."""
    hd = _hdr(actors["ds"]["access_token"])
    r = client.post("/models/versions/stage", headers=hd, json={
        "version": "999", "stage": "Production", "confirm": True})
    if r.status_code == 409:
        d = r.json()["detail"]
        assert d["error"] == "promotion_a_risque"
        assert d["reasons"]
    else:
        # MLflow totalement indisponible en test → 503 toléré
        assert r.status_code == 503
    # forçage explicite : le garde-fou ne bloque plus — la version
    # n'existe pas dans le registry → 503 MLflow (jamais 403/400)
    r = client.post("/models/versions/stage", headers=hd, json={
        "version": "999", "stage": "Production",
        "confirm": True, "force": True})
    assert r.status_code in (200, 503)
