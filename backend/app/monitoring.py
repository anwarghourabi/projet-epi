"""Monitoring de l'API : métriques Prometheus et journal structuré (JSON) des prédictions.

- Les métriques sont exposées sur GET /metrics et lues par Prometheus toutes les 15 s.
- Chaque prédiction (ou erreur) est écrite sur une ligne JSON dans logs/predictions.jsonl.
  Ce journal sert ensuite à détecter le drift (src/monitoring/drift.py).

Les caractéristiques d'image (luminosité, contraste, netteté) sont calculées exactement comme dans
notebooks/eda.ipynb, pour pouvoir les comparer à la référence reports/eda_reference.json.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat
from prometheus_client import Counter, Gauge, Histogram

# --- Métriques Prometheus (définies une seule fois, au niveau du module) ---
REQUESTS = Counter("epi_requests_total", "Requêtes reçues sur les routes de prédiction", ["route", "status"])
LATENCY = Histogram("epi_inference_latency_seconds", "Temps d'inférence du modèle (s)",
                    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5))
REQUEST_LATENCY = Histogram("epi_request_latency_seconds", "Temps total de traitement d'une requête (s)", ["route"],
                            buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10))
DETECTIONS = Counter("epi_detections_total", "Objets détectés, par classe", ["class_name"])
MISSING_PPE = Counter("epi_missing_ppe_total", "EPI manquants détectés (alertes de sécurité), par classe",
                      ["class_name"])
NONCOMPLIANT = Counter("epi_noncompliant_images_total", "Images avec au moins un EPI manquant")
CONFIDENCE = Histogram("epi_detection_confidence", "Confiance des détections",
                       buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
BRIGHTNESS = Histogram("epi_image_brightness", "Luminosité moyenne des images reçues (0-255)",
                       buckets=(40, 60, 80, 100, 120, 140, 160, 180, 200, 255))
MODEL_LOADED = Gauge("epi_model_loaded", "1 si le modèle est chargé, 0 sinon")
MODEL_INFO = Gauge("epi_model_info", "Version du modèle servi (valeur toujours 1)", ["version"])


def image_features(image: Image.Image) -> dict:
    """Résolution, luminosité, contraste et netteté (même calcul que notebooks/eda.ipynb)."""
    gray = image.convert("L")
    stat = ImageStat.Stat(gray)
    g = np.asarray(gray.resize((256, 256)), dtype=np.float32)
    sharp = float(np.var(np.diff(g, 2, axis=0)) + np.var(np.diff(g, 2, axis=1)))
    return {"width": image.width, "height": image.height, "brightness": round(stat.mean[0], 3),
            "contrast": round(stat.stddev[0], 3), "sharpness": round(sharp, 3)}


def record_prediction(detections: list[dict], alerts: list[dict], latency_ms: float, features: dict) -> None:
    """Met à jour les métriques Prometheus après une prédiction réussie."""
    LATENCY.observe(latency_ms / 1000)
    BRIGHTNESS.observe(features["brightness"])
    for d in detections:
        DETECTIONS.labels(d["class_name"]).inc()
        CONFIDENCE.observe(d["confidence"])
    for a in alerts:
        MISSING_PPE.labels(a["class_name"]).inc(a["count"])
    if alerts:
        NONCOMPLIANT.inc()


class PredictionLog:
    """Journal JSON lines des prédictions, avec rotation (5 fichiers de 10 Mo).

    Si le dossier n'est pas accessible en écriture, l'API continue de fonctionner et le signale une fois.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.logger = logging.getLogger(f"epi-predictions:{self.path}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.enabled = True
        if not self.logger.handlers:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                handler = logging.handlers.RotatingFileHandler(self.path, maxBytes=10_000_000, backupCount=5,
                                                               encoding="utf-8")
                handler.setFormatter(logging.Formatter("%(message)s"))
                self.logger.addHandler(handler)
            except OSError as err:
                self.enabled = False
                logging.getLogger("epi-api").warning("Journal des prédictions désactivé (%s) : %s", self.path, err)

    def write(self, **record) -> None:
        if not self.enabled:
            return
        record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **record}
        self.logger.info(json.dumps(record, ensure_ascii=False))
