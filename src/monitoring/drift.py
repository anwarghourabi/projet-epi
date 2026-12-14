"""Détection de drift : compare les images reçues en production à celles de l'entraînement.

- Référence : reports/eda_reference.json (écrit par notebooks/eda.ipynb à partir des images de train).
- Production : logs/predictions.jsonl (écrit par l'API à chaque prédiction).

Deux types de drift sont mesurés avec Evidently :
- drift des données : luminosité, contraste et netteté des images (distance de Wasserstein) ;
- drift des prédictions : répartition des classes détectées, comparée à celle des boîtes du train
  (distance de Jensen-Shannon).

Sorties : reports/drift_report.html (rapport Evidently), reports/drift.json (résumé), et, si --pushgateway
est donné, des métriques envoyées à Prometheus (epi_drift_score, epi_data_drift_detected) pour Grafana et les alertes.

Usage :
    python -m src.monitoring.drift                                # dernières 500 prédictions
    python -m src.monitoring.drift --last 200 --pushgateway localhost:9091
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.metrics import ValueDrift

IMAGE_FEATURES = ["brightness", "contrast", "sharpness"]
# Distance de Wasserstein divisée par l'écart-type de la référence. Avec 50 à 500 images, deux échantillons
# de la même distribution donnent environ 0,1 à 0,2 : le seuil 0,3 évite les fausses alertes.
NUM_METHOD, NUM_THRESHOLD = "wasserstein", 0.3
CAT_METHOD, CAT_THRESHOLD = "jensenshannon", 0.1
MIN_IMAGES = 50                                      # en dessous, l'échantillon est trop petit pour conclure
DRIFT_SHARE = 0.5                                   # drift global si au moins la moitié des mesures dérivent


def load_reference(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Caractéristiques des images de train et répartition de leurs classes (≈ 10 000 boîtes)."""
    ref = json.loads(path.read_text())
    images = pd.DataFrame({k: ref[k]["values"] for k in IMAGE_FEATURES})
    freqs = ref["class_frequencies"]
    classes = [c for c, f in freqs.items() for _ in range(round(f * 10_000))]
    return images, pd.DataFrame({"class_name": classes})


def load_production(path: Path, last: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Les `last` dernières prédictions réussies du journal de l'API."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == 200 and all(k in rec for k in IMAGE_FEATURES):
            records.append(rec)
    records = records[-last:]
    images = pd.DataFrame([{k: r[k] for k in IMAGE_FEATURES} for r in records], columns=IMAGE_FEATURES)
    classes = [c for r in records for c, n in r.get("counts", {}).items() for _ in range(n)]
    return images, pd.DataFrame({"class_name": classes})


def compute_drift(ref_images: pd.DataFrame, ref_classes: pd.DataFrame,
                  cur_images: pd.DataFrame, cur_classes: pd.DataFrame, html: Path | None = None) -> dict:
    """Lance les rapports Evidently et renvoie un résumé {mesure: {score, seuil, drift}}."""
    columns = {}
    report = Report([ValueDrift(column=c, method=NUM_METHOD, threshold=NUM_THRESHOLD) for c in IMAGE_FEATURES])
    snap = report.run(cur_images.astype(float), ref_images.astype(float))
    for metric, col in zip(snap.dict()["metrics"], IMAGE_FEATURES):
        score = float(metric["value"])
        columns[col] = {"score": round(score, 4), "threshold": NUM_THRESHOLD, "drift": score > NUM_THRESHOLD}
    if html:
        html.parent.mkdir(parents=True, exist_ok=True)
        snap.save_html(str(html))

    if len(cur_classes):
        snap_c = Report([ValueDrift(column="class_name", method=CAT_METHOD, threshold=CAT_THRESHOLD)]).run(
            cur_classes, ref_classes)
        score = float(snap_c.dict()["metrics"][0]["value"])
        columns["predicted_classes"] = {"score": round(score, 4), "threshold": CAT_THRESHOLD,
                                        "drift": score > CAT_THRESHOLD}
        if html:
            snap_c.save_html(str(html.with_name(html.stem + "_classes.html")))

    share = sum(c["drift"] for c in columns.values()) / len(columns)
    return {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_images": len(cur_images), "n_detections": len(cur_classes), "columns": columns,
            "drift_share": round(share, 3), "dataset_drift": share >= DRIFT_SHARE}


def push_metrics(result: dict, gateway: str) -> None:
    """Envoie les scores à la Pushgateway Prometheus (lus par Grafana et les règles d'alerte)."""
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    score = Gauge("epi_drift_score", "Score de drift par mesure (Wasserstein ou Jensen-Shannon)", ["feature"],
                  registry=reg)
    for name, col in result["columns"].items():
        score.labels(name).set(col["score"])
    Gauge("epi_data_drift_detected", "1 si un drift global est détecté", registry=reg).set(int(result["dataset_drift"]))
    Gauge("epi_drift_share", "Part des mesures en drift", registry=reg).set(result["drift_share"])
    Gauge("epi_drift_images", "Nombre d'images analysées", registry=reg).set(result["n_images"])
    Gauge("epi_drift_last_run_timestamp_seconds", "Date du dernier calcul de drift", registry=reg).set_to_current_time()
    push_to_gateway(gateway, job="epi-drift", registry=reg)


def run(reference: Path, log: Path, out_dir: Path, last: int = 500, pushgateway: str | None = None) -> dict:
    if not reference.exists():
        raise FileNotFoundError(f"{reference} introuvable : exécuter notebooks/eda.ipynb (section 5)")
    if not log.exists():
        raise FileNotFoundError(f"{log} introuvable : envoyer d'abord des images à l'API")
    ref_images, ref_classes = load_reference(reference)
    cur_images, cur_classes = load_production(log, last)
    if len(cur_images) < MIN_IMAGES:
        result = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "n_images": len(cur_images), "skipped": f"moins de {MIN_IMAGES} images en production",
                  "dataset_drift": False}
    else:
        result = compute_drift(ref_images, ref_classes, cur_images, cur_classes, out_dir / "drift_report.html")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "drift.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    if pushgateway and "columns" in result:
        push_metrics(result, pushgateway)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", type=Path, default=Path("reports/eda_reference.json"))
    parser.add_argument("--log", type=Path, default=Path("logs/predictions.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--last", type=int, default=500, help="nombre de prédictions récentes analysées")
    parser.add_argument("--pushgateway", help="adresse de la Pushgateway, ex. localhost:9091")
    args = parser.parse_args()
    result = run(args.reference, args.log, args.out, args.last, args.pushgateway)
    if "skipped" in result:
        print(f"Analyse sautée : {result['skipped']} ({result['n_images']}).")
        return
    print(f"{result['n_images']} images analysées, {result['n_detections']} détections")
    for name, col in result["columns"].items():
        print(f"  {name:18s} score {col['score']:.3f} (seuil {col['threshold']})  {'DRIFT' if col['drift'] else 'ok'}")
    print("Drift global :", "OUI" if result["dataset_drift"] else "non", f"({result['drift_share']:.0%} des mesures)")
    print(f"Rapport : {args.out / 'drift_report.html'}")


if __name__ == "__main__":
    main()
