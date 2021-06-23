"""
flask app tests with a fake service so we don't need a checkpoint.
"""
import json

import pytest

from app import create_app


class FakeService:
    def __init__(self):
        self.calls = []

    def reply(self, msg, beam=None, max_len=None):
        self.calls.append((msg, beam))
        return "echo: " + msg


@pytest.fixture
def client():
    svc = FakeService()
    app = create_app(service=svc)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c, svc


def test_index_renders(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200
    assert b"chatbot" in r.data.lower() or b"chat" in r.data.lower()


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_chat_round_trip(client):
    c, svc = client
    r = c.post("/chat", json={"message": "hi", "beam": 5})
    assert r.status_code == 200
    body = r.get_json()
    assert body["reply"] == "echo: hi"
    assert svc.calls == [("hi", 5)]


def test_chat_empty_400(client):
    c, _ = client
    r = c.post("/chat", json={"message": "   "})
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_chat_default_beam(client):
    c, svc = client
    r = c.post("/chat", json={"message": "hello"})
    assert r.status_code == 200
    assert svc.calls[-1] == ("hello", 5)
