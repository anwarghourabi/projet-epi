"""Détection de drift (src/monitoring/drift.py) sur des données synthétiques."""
import json

import numpy as np
import pytest

pytest.importorskip("evidently")
from src.monitoring import drift  # noqa: E402

CLASSES = {"helmet": 0.4, "no_helmet": 0.1, "vest": 0.3, "Person": 0.2}


@pytest.fixture
def reference(tmp_path):
    rng = np.random.default_rng(0)
    ref = {k: {"values": list(rng.normal(m, s, 800))} for k, m, s in
           (("brightness", 118, 20), ("contrast", 61, 10), ("sharpness", 1200, 400),
            ("width", 2048, 1), ("height", 1360, 1))}
    ref["class_frequencies"] = CLASSES
    path = tmp_path / "eda_reference.json"
    path.write_text(json.dumps(ref))
    return path


def write_log(path, n, brightness=118, contrast=61, classes=CLASSES, seed=1):
    rng = np.random.default_rng(seed)
    names, probs = list(classes), list(classes.values())
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"status": 400, "error": "pas une image"}) + "\n")   # ignorée
        for _ in range(n):
            picks = rng.choice(names, 15, p=probs)
            counts = {c: int((picks == c).sum()) for c in names if (picks == c).any()}
            f.write(json.dumps({"status": 200, "brightness": rng.normal(brightness, 20),
                                "contrast": rng.normal(contrast, 10), "sharpness": rng.normal(1200, 400),
                                "width": 2048, "height": 1360, "counts": counts}) + "\n")
    return path


def test_no_drift_on_similar_images(reference, tmp_path):
    log = write_log(tmp_path / "predictions.jsonl", 100)
    result = drift.run(reference, log, tmp_path / "out")
    assert result["n_images"] == 100 and result["dataset_drift"] is False
    assert (tmp_path / "out/drift_report.html").exists()
    assert json.loads((tmp_path / "out/drift.json").read_text())["dataset_drift"] is False


def test_drift_on_dark_images(reference, tmp_path):
    """Chantier filmé de nuit : images bien plus sombres et moins contrastées."""
    log = write_log(tmp_path / "predictions.jsonl", 100, brightness=60, contrast=35)
    result = drift.run(reference, log, tmp_path / "out")
    assert result["columns"]["brightness"]["drift"] and result["columns"]["contrast"]["drift"]
    assert result["dataset_drift"] is True


def test_prediction_drift_on_class_mix(reference, tmp_path):
    log = write_log(tmp_path / "predictions.jsonl", 100, classes={"no_helmet": 0.7, "Person": 0.3})
    result = drift.run(reference, log, tmp_path / "out")
    assert result["columns"]["predicted_classes"]["drift"]


def test_too_few_images_is_skipped(reference, tmp_path):
    log = write_log(tmp_path / "predictions.jsonl", 10)
    result = drift.run(reference, log, tmp_path / "out")
    assert "skipped" in result and result["dataset_drift"] is False


def test_last_keeps_only_recent_predictions(reference, tmp_path):
    log = write_log(tmp_path / "predictions.jsonl", 120)
    assert drift.run(reference, log, tmp_path / "out", last=60)["n_images"] == 60


def test_push_metrics(monkeypatch, reference, tmp_path):
    sent = {}
    monkeypatch.setattr("prometheus_client.push_to_gateway",
                        lambda gateway, job, registry: sent.update(gateway=gateway, job=job, registry=registry))
    log = write_log(tmp_path / "predictions.jsonl", 100, brightness=60, contrast=35)
    drift.run(reference, log, tmp_path / "out", pushgateway="pushgateway:9091")
    assert sent["gateway"] == "pushgateway:9091" and sent["job"] == "epi-drift"
    assert sent["registry"].get_sample_value("epi_data_drift_detected") == 1
    assert sent["registry"].get_sample_value("epi_drift_score", {"feature": "brightness"}) > 0.3
