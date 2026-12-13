import pytest
from conftest import make_papers
from fastapi.testclient import TestClient

from digest import service
from digest.api import create_app

FAVORITES = {"2611.00001": {"id": "2611.00001", "title": "Graph", "abstract": "graph graph"}}


def fetch_favorites(ids):
    return [FAVORITES[i] for i in ids if i in FAVORITES]


@pytest.fixture
def client(settings, embedder, sessions):
    app = create_app(settings, embedder, sessions, fetch_favorites)
    with TestClient(app) as test_client:
        yield test_client


def test_health_without_batches(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["batch"] is None and body["papers"] == 0


def test_onboarding_validation(client):
    assert client.post("/users", json={"id": 1}).status_code == 422
    missing = client.post("/users", json={"id": 1, "favorites": ["2611.99999"]})
    assert missing.status_code == 422 and "2611.99999" in missing.json()["detail"]
    bad_id = client.post("/users", json={"id": 1, "description": "x", "favorites": ["abc"]})
    assert bad_id.status_code == 422
    assert client.get("/users/1").status_code == 404


def test_full_flow(client, sessions, embedder):
    with sessions() as session:
        service.ingest(session, embedder, make_papers())
    created = client.post(
        "/users",
        json={
            "id": 42,
            "description": "recommend retrieval",
            "keywords": ["retrieval"],
            "favorites": ["2611.00001"],
        },
    )
    assert created.status_code == 201
    assert created.json()["favorites"] == ["2611.00001"]
    assert client.get("/health").json()["papers"] == 60

    digest = client.get("/users/42/digest").json()
    assert digest["batch"] == "2026-12-07" and not digest["empty"]
    assert client.get("/users/42/digest").json()["items"] == digest["items"]
    first = digest["items"][0]
    assert first["url"] == f"http://t/r/{first['impression_id']}"

    impression = first["impression_id"]
    reacted = client.post("/reactions", json={"impression_id": impression, "action": "save"})
    assert reacted.json() == {"impression_id": impression, "action": "save"}
    bad = client.post("/reactions", json={"impression_id": impression, "action": "x"})
    assert bad.status_code == 422
    assert [i["paper_id"] for i in client.get("/users/42/saved").json()] == [first["paper_id"]]

    redirect = client.get(f"/r/{first['impression_id']}", follow_redirects=False)
    assert redirect.status_code == 302
    assert redirect.headers["location"] == f"https://arxiv.org/abs/{first['paper_id']}"
    assert client.get("/r/999999", follow_redirects=False).status_code == 404

    paused = client.patch("/users/42", json={"status": "paused"}).json()
    assert paused["status"] == "paused"
    changed = client.patch("/users/42", json={"keywords": ["graph"]}).json()
    assert changed["keywords"] == ["graph"] and changed["favorites"] == ["2611.00001"]

    assert client.delete("/users/42").status_code == 204
    assert client.get("/users/42").status_code == 404
    assert client.get("/users/42/digest").status_code == 404


def test_admin_reload_requires_token(settings, embedder, sessions):
    app = create_app(settings.model_copy(update={"admin_token": "s"}), embedder, sessions)
    with TestClient(app) as client:
        assert client.post("/admin/reload").status_code == 403
        assert client.post("/admin/reload", headers={"X-Admin-Token": "s"}).status_code == 200


def test_metrics_need_admin_token_and_dashboard_is_served(settings, embedder, sessions):
    guarded = settings.model_copy(update={"admin_token": "secret"})
    client = TestClient(create_app(guarded, embedder, sessions, lambda ids: []))
    assert client.get("/admin/metrics").status_code == 403
    response = client.get("/admin/metrics", headers={"X-Admin-Token": "secret"}, params={"days": 7})
    assert response.status_code == 200
    assert response.json()["pilot"]["blinded"] is True
    page = client.get("/dashboard")
    assert page.status_code == 200 and "admin/metrics" in page.text
