"""Tests d'intégration de l'API : contrat des réponses (payload), en-têtes, latence, environnement.

Ils passent par le vrai serveur ASGI (TestClient) avec le faux modèle ONNX de conftest.py.
Les mêmes vérifications tournent contre un conteneur déployé avec scripts/smoke_test.py (workflow CD).
"""
import statistics
import time

import pytest
from conftest import NAMES, image_bytes, make_client

LATENCY_BUDGET_MS = 1000   # même seuil que configs/success_criteria.yaml (latency_ms_onnx_fp32)


def post(client, route="/predict", **kwargs):
    return client.post(route, files={"file": ("chantier.jpg", image_bytes(1280, 720), "image/jpeg")}, **kwargs)


def test_predict_payload_contract(client):
    """Chaque champ documenté dans /docs est présent avec le bon type : le frontend en dépend."""
    body = post(client).json()
    assert set(body) == {"detections", "alerts", "compliant", "counts", "image_width", "image_height",
                         "latency_ms", "model_version"}
    assert (body["image_width"], body["image_height"]) == (1280, 720)
    for det in body["detections"]:
        assert det["class_name"] == NAMES[det["class_id"]]
        assert 0 <= det["confidence"] <= 1
        box = det["bbox"]
        assert 0 <= box["x1"] < box["x2"] <= 1280 and 0 <= box["y1"] < box["y2"] <= 720
    assert body["compliant"] is (len(body["alerts"]) == 0)
    assert sum(body["counts"].values()) == len(body["detections"])


def test_openapi_documents_every_route(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model/metadata", "/predict", "/predict/visualize", "/metrics"} <= set(paths)


def test_response_headers(client):
    r = post(client)
    assert len(r.headers["X-Request-Id"]) >= 8
    r = post(client, "/predict/visualize")
    assert r.headers["content-type"] == "image/jpeg"
    assert float(r.headers["X-Latency-Ms"]) >= 0


def test_latency_within_budget(client):
    """p95 sur 20 requêtes, mesuré côté client (réseau ASGI + décodage + inférence + JSON)."""
    post(client)  # échauffement (première session ONNX)
    timings = []
    for _ in range(20):
        start = time.perf_counter()
        assert post(client).status_code == 200
        timings.append((time.perf_counter() - start) * 1000)
    p95 = statistics.quantiles(timings, n=20)[-1]
    assert p95 < LATENCY_BUDGET_MS, f"p95 = {p95:.0f} ms"


@pytest.mark.parametrize("env", ["staging", "production"])
def test_environment_comes_from_variables(monkeypatch, fake_model, env):
    """En staging et en prod, APP_ENV et APP_VERSION viennent du conteneur (deploy/*.env, build CD)."""
    monkeypatch.setenv("APP_ENV", env)
    monkeypatch.setenv("APP_VERSION", "sha-1234567")
    with make_client(monkeypatch, fake_model) as c:
        body = c.get("/health").json()
    assert (body["environment"], body["app_version"]) == (env, "sha-1234567")
