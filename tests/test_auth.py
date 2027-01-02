"""Tests de l'authentification JWT (register / login / routes protégées)."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("AUTH_DB", str(Path(tempfile.mkdtemp()) / "test_users.db"))
os.environ.setdefault("JWT_SECRET", "test-secret")
os.environ.setdefault("PREDICTIONS_DB", str(Path(tempfile.mkdtemp()) / "test_pred.db"))

from api import auth
from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def token(client):
    r = client.post("/auth/register",
                    json={"username": "testuser", "password": "motdepasse123"})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def test_health_public(client):
    assert client.get("/health").status_code == 200


def test_protected_requires_auth(client):
    assert client.get("/predictions").status_code == 401
    assert client.post("/predict", json={"complaints": []}).status_code == 401


def test_register_and_login(client):
    r = client.post("/auth/register",
                    json={"username": "alice", "password": "alicepass1"})
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer"
    assert r.json()["access_token"]

    r = client.post("/auth/login",
                    json={"username": "alice", "password": "alicepass1"})
    assert r.status_code == 200
    assert r.json()["username"] == "alice"


def test_login_wrong_password(client):
    r = client.post("/auth/login",
                    json={"username": "alice", "password": "wrongpass"})
    assert r.status_code == 401


def test_duplicate_username(client):
    r = client.post("/auth/register",
                    json={"username": "alice", "password": "alicepass1"})
    assert r.status_code == 400


def test_short_password_rejected(client):
    r = client.post("/auth/register",
                    json={"username": "bob", "password": "short"})
    assert r.status_code == 400


def test_protected_with_jwt(client, token):
    # /predictions est désormais réservé au staff ; /profile vérifie le
    # JWT sur une route accessible à tout utilisateur actif.
    r = client.get("/profile",
                   headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert "profile" in r.json()
    r = client.get("/predictions",
                   headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 403  # client ≠ staff


def test_protected_with_api_key(client):
    os.environ["PREDICTION_API_KEY"] = "test-key"
    import api.main as m
    m.API_KEY = "test-key"
    r = client.get("/predictions", headers={"X-API-Key": "test-key"})
    assert r.status_code == 200


def test_invalid_token(client):
    r = client.get("/predictions",
                   headers={"Authorization": "Bearer not-a-token"})
    assert r.status_code == 401


def test_me(client, token):
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["username"] == "testuser"


def test_decode_token_roundtrip():
    token = auth.create_token("roundtrip")
    assert auth.decode_token(token) == "roundtrip"
    assert auth.decode_token(token + "x") is None
