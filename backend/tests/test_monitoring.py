"""Monitoring : /metrics au format Prometheus et journal JSON des prédictions."""
import json
import os
from pathlib import Path

from PIL import Image

from backend.app.monitoring import image_features
from backend.tests.conftest import image_bytes


def read_log() -> list[dict]:
    path = Path(os.environ["PREDICTION_LOG"])
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def metric_value(text: str, name: str) -> float:
    """Somme des valeurs d'une métrique (toutes étiquettes confondues) dans la sortie de /metrics."""
    return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
               if line.startswith(name) and not line.startswith("#"))


def test_metrics_endpoint_exposes_prometheus_format(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "epi_model_loaded 1.0" in r.text
    assert "epi_requests_total" in r.text


def test_prediction_updates_metrics(client):
    before = client.get("/metrics").text
    r = client.post("/predict", files={"file": ("chantier.jpg", image_bytes(), "image/jpeg")})
    assert r.status_code == 200 and "x-request-id" in r.headers
    after = client.get("/metrics").text
    assert metric_value(after, 'epi_requests_total{route="/predict",status="200"}') == \
        metric_value(before, 'epi_requests_total{route="/predict",status="200"}') + 1
    assert metric_value(after, 'epi_missing_ppe_total{class_name="no_helmet"}') == \
        metric_value(before, 'epi_missing_ppe_total{class_name="no_helmet"}') + 1
    assert metric_value(after, "epi_inference_latency_seconds_count") == \
        metric_value(before, "epi_inference_latency_seconds_count") + 1


def test_prediction_is_logged_as_json(client):
    r = client.post("/predict", files={"file": ("chantier.jpg", image_bytes(), "image/jpeg")})
    record = read_log()[-1]
    assert record["request_id"] == r.headers["x-request-id"]
    assert record["status"] == 200 and record["filename"] == "chantier.jpg"
    assert record["counts"] == {"helmet": 1, "no_helmet": 1}
    assert record["alerts"] == {"no_helmet": 1} and record["compliant"] is False
    for key in ("timestamp", "brightness", "contrast", "sharpness", "width", "height", "latency_ms",
                "mean_confidence", "model_version"):
        assert key in record


def test_errors_are_logged_and_counted(client):
    before = metric_value(client.get("/metrics").text, 'epi_requests_total{route="/predict",status="400"}')
    r = client.post("/predict", files={"file": ("x.jpg", b"pas une image", "image/jpeg")})
    assert r.status_code == 400
    record = read_log()[-1]
    assert record["status"] == 400 and "image" in record["error"]
    after = metric_value(client.get("/metrics").text, 'epi_requests_total{route="/predict",status="400"}')
    assert after == before + 1


def test_model_absent_sets_gauge_to_zero(client_without_model):
    assert "epi_model_loaded 0.0" in client_without_model.get("/metrics").text


def test_image_features_match_expectations():
    dark = image_features(Image.new("RGB", (100, 50), (20, 20, 20)))
    bright = image_features(Image.new("RGB", (100, 50), (230, 230, 230)))
    assert dark["width"] == 100 and dark["height"] == 50
    assert dark["brightness"] < 30 < 200 < bright["brightness"]
    assert dark["contrast"] == 0 and dark["sharpness"] == 0     # image uniforme : ni contraste ni détails
