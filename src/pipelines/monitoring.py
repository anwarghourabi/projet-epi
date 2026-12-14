"""Flow de surveillance : drift des images reçues par l'API, puis ré-entraînement si besoin.

Lit logs/predictions.jsonl, compare aux statistiques de l'EDA (src/monitoring/drift.py),
écrit reports/drift_report.html et drift.json, publie les scores sur la Pushgateway
(panneau Drift de Grafana, alerte EpiDataDrift) et, si le drift est confirmé,
lance le flow epi-training avec force=True (configs/pipeline.yaml, monitoring.retrain_on_drift)
et, si GITHUB_CT_TOKEN est défini, déclenche le workflow CT sur GitHub (monitoring.github_dispatch).

Usage : python -m src.pipelines.monitoring [--no-retrain] [--quick]
"""
import argparse
import json
import os
import urllib.request

from prefect import flow, get_run_logger, task

from src.pipelines.common import load_config, resolve, status_hooks
from src.pipelines.training import training_flow


@task(retries=2, retry_delay_seconds=20)
def detect_drift(reference: str, log: str, last: int, pushgateway: str) -> dict:
    """Retenté si la Pushgateway ne répond pas ; journal absent = rien à analyser (pas une erreur)."""
    from src.monitoring.drift import run

    if not resolve(log).exists():
        get_run_logger().warning("%s absent : l'API n'a encore reçu aucune image", log)
        return {"skipped": "journal absent", "dataset_drift": False, "n_images": 0}
    return run(resolve(reference), resolve(log), resolve("reports"), last, pushgateway or None)


@task(retries=2, retry_delay_seconds=30)
def request_github_retraining(result: dict, repo: str, token: str) -> None:
    """Événement repository_dispatch « drift-detected » : lance .github/workflows/ct.yml."""
    payload = {"event_type": "drift-detected",
               "client_payload": {"drift_share": result["drift_share"], "n_images": result["n_images"],
                                  "scores": {k: round(c["score"], 3) for k, c in result["columns"].items()}}}
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/dispatches", method="POST",
                                 data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=30) as resp:   # 204 attendu ; une erreur HTTP lève une exception
        get_run_logger().info("Workflow CT déclenché sur GitHub (%s, HTTP %s)", repo, resp.status)


@flow(name="epi-monitoring", log_prints=True, **status_hooks("monitoring"))
def monitoring_flow(retrain_on_drift: bool | None = None, quick: bool = False, log: str | None = None) -> dict:
    """log : journal de prédictions analysé (défaut : celui de la config, l'API de dev).
    Pour la production : logs/production/predictions.jsonl (déploiement drift-prod)."""
    cfg = load_config()
    mon = cfg["monitoring"]
    result = detect_drift(mon["reference"], log or mon["log"], mon["last"], cfg["pushgateway"])
    if "skipped" in result:
        print(f"Analyse sautée : {result['skipped']} ({result['n_images']} image(s)).")
        return {"drift": False, "retrained": False}

    for name, col in result["columns"].items():
        print(f"{name:18s} score {col['score']:.3f} (seuil {col['threshold']})  {'DRIFT' if col['drift'] else 'ok'}")
    print("Drift global :", "OUI" if result["dataset_drift"] else "non", f"({result['drift_share']:.0%})")

    token = os.getenv("GITHUB_CT_TOKEN")
    dispatched = bool(result["dataset_drift"] and mon.get("github_dispatch") and token)
    if dispatched:
        request_github_retraining(result, mon["github_repo"], token)

    retrain = mon["retrain_on_drift"] if retrain_on_drift is None else retrain_on_drift
    if result["dataset_drift"] and retrain:
        print("Drift confirmé : lancement du ré-entraînement.")
        training = training_flow(quick=quick, force=True)
        return {"drift": True, "retrained": True, "training": training, "github_ct": dispatched}
    return {"drift": result["dataset_drift"], "retrained": False, "github_ct": dispatched}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surveillance du drift orchestrée par Prefect")
    parser.add_argument("--no-retrain", action="store_true", help="ne pas ré-entraîner même en cas de drift")
    parser.add_argument("--quick", action="store_true", help="ré-entraînement de démo si drift")
    args = parser.parse_args()
    monitoring_flow(retrain_on_drift=False if args.no_retrain else None, quick=args.quick)
