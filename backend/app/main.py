"""API FastAPI du détecteur d'EPI.

Lancement local (depuis la racine du dépôt) :
    uvicorn backend.app.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""
from __future__ import annotations

import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import onnxruntime as ort
import yaml
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .inference import ALERT_MESSAGES, Detector, build_alerts, draw_detections
from .monitoring import (
    MODEL_INFO,
    MODEL_LOADED,
    REQUEST_LATENCY,
    REQUESTS,
    PredictionLog,
    image_features,
    record_prediction,
)
from .schemas import HealthResponse, ModelMetadata, PredictionResponse

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(os.getenv("API_CONFIG", str(ROOT / "configs" / "api.yaml")))


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Lit configs/api.yaml ; une variable d'environnement du même nom en majuscules l'emporte."""
    cfg = {"model_path": "models/best.onnx", "metrics_path": "reports/metrics.json", "conf_threshold": 0.25,
           "iou_threshold": 0.7, "conflict_iou": 0.45, "max_upload_mb": 10, "cors_origins": "*",
           "prediction_log": "logs/predictions.jsonl", "app_env": "dev", "app_version": "local"}
    if path.exists():
        cfg.update(yaml.safe_load(path.read_text()) or {})
    for key in cfg:
        if os.getenv(key.upper()) is not None:
            cfg[key] = os.environ[key.upper()]
    for key in ("model_path", "metrics_path", "prediction_log"):
        cfg[key] = str(ROOT / cfg[key]) if not Path(cfg[key]).is_absolute() else cfg[key]
    return cfg


CONFIG = load_config()
MODEL_PATH = CONFIG["model_path"]
METRICS_PATH = CONFIG["metrics_path"]
CONF = float(CONFIG["conf_threshold"])
IOU = float(CONFIG["iou_threshold"])
CONFLICT_IOU = float(CONFIG["conflict_iou"])
MAX_UPLOAD_MB = float(CONFIG["max_upload_mb"])
PREDICT_ROUTES = ("/predict", "/predict/visualize")
METRIC_KEYS = ["test_mAP50", "test_mAP50_95", "test_precision", "test_recall",
               "onnx_mAP50_95", "latency_ms_onnx_fp32"]

log = logging.getLogger("epi-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois au démarrage. S'il est absent, l'API démarre quand même
    et les routes de prédiction répondent 503."""
    try:
        app.state.detector = Detector(MODEL_PATH, conf=CONF, iou=IOU, conflict_iou=CONFLICT_IOU)
        log.info("Modèle chargé : %s (version %s)", MODEL_PATH, app.state.detector.version)
    except Exception as err:  # fichier manquant ou modèle illisible
        app.state.detector = None
        log.error("Modèle non chargé (%s) : %s", MODEL_PATH, err)
    detector = app.state.detector
    MODEL_LOADED.set(1 if detector else 0)
    MODEL_INFO.clear()
    if detector:
        MODEL_INFO.labels(detector.version).set(1)
    app.state.prediction_log = PredictionLog(CONFIG["prediction_log"])
    try:
        metrics = json.loads(Path(METRICS_PATH).read_text())
        app.state.metrics = {k: float(metrics[k]) for k in METRIC_KEYS if k in metrics}
    except (OSError, ValueError):
        app.state.metrics = {}
    yield


app = FastAPI(
    title="API de détection des EPI",
    description="Détecte casques, gilets, gants, lunettes, bottes et leur absence sur une image de chantier "
                "(YOLO11s exporté en ONNX).",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=str(CONFIG["cors_origins"]).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Latency-Ms", "X-Alerts", "X-Model-Version", "X-Request-Id"],
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    """Compte les requêtes de prédiction par statut, mesure leur durée et journalise les erreurs."""
    if request.url.path not in PREDICT_ROUTES:
        return await call_next(request)
    request.state.request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    route = request.url.path
    REQUESTS.labels(route, str(response.status_code)).inc()
    REQUEST_LATENCY.labels(route).observe(duration)
    response.headers["X-Request-Id"] = request.state.request_id
    if response.status_code >= 400:
        request.app.state.prediction_log.write(
            request_id=request.state.request_id, route=route, status=response.status_code,
            error=getattr(request.state, "error", None), duration_ms=round(duration * 1000, 1))
    return response


def log_prediction(request: Request, file: UploadFile, features: dict, detections: list[dict],
                   alerts: list[dict], latency: float, detector: Detector) -> None:
    """Met à jour les métriques et écrit la prédiction dans le journal JSON (utilisé pour le drift)."""
    record_prediction(detections, alerts, latency, features)
    counts: dict[str, int] = {}
    for d in detections:
        counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
    confs = [d["confidence"] for d in detections]
    request.app.state.prediction_log.write(
        request_id=getattr(request.state, "request_id", None), route=request.url.path, status=200,
        filename=file.filename, model_version=detector.version, latency_ms=round(latency, 1),
        **features, n_detections=len(detections), counts=counts,
        mean_confidence=round(float(sum(confs) / len(confs)), 4) if confs else None,
        alerts={a["class_name"]: a["count"] for a in alerts}, compliant=not alerts)


def get_detector(request: Request) -> Detector:
    detector = request.app.state.detector
    if detector is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé : vérifiez MODEL_PATH.")
    return detector


async def read_image(file: UploadFile) -> Image.Image:
    """Lit l'upload et vérifie que c'est bien une image ; sinon 400."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Fichier vide.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Image trop lourde (max {MAX_UPLOAD_MB:g} Mo).")
    try:
        Image.open(io.BytesIO(data)).verify()
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")  # respecte l'orientation des photos de téléphone
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise HTTPException(status_code=400, detail="Le fichier envoyé n'est pas une image valide (JPEG, PNG…).")
    return image


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    """Garde le message d'erreur pour le journal, puis répond comme FastAPI le fait par défaut."""
    request.state.error = exc.detail
    return await http_exception_handler(request, exc)


@app.get("/metrics", tags=["Monitoring"], response_class=Response,
         responses={200: {"content": {"text/plain": {}}, "description": "Métriques au format Prometheus"}})
def metrics() -> Response:
    """Métriques Prometheus : requêtes, latence, détections par classe, EPI manquants, confiance, luminosité."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health", response_model=HealthResponse, tags=["Service"])
def health(request: Request) -> HealthResponse:
    """État du service : modèle chargé ou non, GPU disponible, version du modèle."""
    detector = request.app.state.detector
    return HealthResponse(
        status="ok" if detector else "degraded",
        model_loaded=detector is not None,
        model_version=detector.version if detector else None,
        gpu_available="CUDAExecutionProvider" in ort.get_available_providers(),
        execution_provider=detector.provider if detector else None,
        environment=str(CONFIG["app_env"]),
        app_version=str(CONFIG["app_version"]),
    )


@app.get("/model/metadata", response_model=ModelMetadata, tags=["Modèle"])
def model_metadata(request: Request) -> ModelMetadata:
    """Nom, architecture, classes, seuils et métriques de test du modèle servi."""
    detector = get_detector(request)
    return ModelMetadata(
        name="epi-detector",
        architecture="YOLO11s (Ultralytics), export ONNX FP32",
        version=detector.version,
        input_size=detector.imgsz,
        classes=detector.names,
        alert_classes=list(ALERT_MESSAGES),
        conf_threshold=detector.conf,
        iou_threshold=detector.iou,
        metrics=request.app.state.metrics,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
async def predict(request: Request, file: UploadFile = File(..., description="Image JPEG ou PNG"),
                  conf: float | None = Query(None, ge=0, le=1, description="Seuil de confiance (défaut 0,25)")):
    """Détecte les EPI sur l'image et renvoie les boîtes, les alertes et la latence serveur."""
    detector = get_detector(request)
    image = await read_image(file)
    detections, latency = await run_in_threadpool(detector.predict, image, conf)
    alerts = build_alerts(detections)
    log_prediction(request, file, image_features(image), detections, alerts, latency, detector)
    counts: dict[str, int] = {}
    for d in detections:
        counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
    return PredictionResponse(
        detections=detections, alerts=alerts, compliant=not alerts, counts=counts,
        image_width=image.width, image_height=image.height,
        latency_ms=round(latency, 1), model_version=detector.version,
    )


@app.post("/predict/visualize", tags=["Prédiction"],
          responses={200: {"content": {"image/jpeg": {}}, "description": "Image annotée"}})
async def predict_visualize(request: Request, file: UploadFile = File(..., description="Image JPEG ou PNG"),
                            conf: float | None = Query(None, ge=0, le=1)):
    """Renvoie l'image avec les boîtes dessinées (vert = EPI porté, rouge = EPI manquant)."""
    detector = get_detector(request)
    image = await read_image(file)
    detections, latency = await run_in_threadpool(detector.predict, image, conf)
    log_prediction(request, file, image_features(image), detections, build_alerts(detections), latency, detector)
    annotated = draw_detections(image, detections)
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=90)
    return Response(content=buf.getvalue(), media_type="image/jpeg", headers={
        "X-Latency-Ms": f"{latency:.1f}",
        "X-Alerts": str(sum(a["count"] for a in build_alerts(detections))),
        "X-Model-Version": detector.version,
    })
