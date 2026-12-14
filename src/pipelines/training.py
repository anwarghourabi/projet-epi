"""Flow de ré-entraînement : ingestion -> dvc repro -> contrôle qualité -> promotion ou retour arrière.

1. ingestion des nouvelles images (sous-flow epi-ingestion) ;
2. sans assez de nouvelles images (configs/pipeline.yaml, training.min_new_images), on s'arrête,
   sauf si force=True (drift détecté, lancement manuel) ;
3. `dvc repro` rejoue clean -> split -> train -> evaluate (evaluate enregistre la version au Model Registry) ;
4. le candidat doit respecter configs/success_criteria.yaml ET battre le modèle en production
   (reports/metrics.json du dernier commit) ;
5. accepté : models/best.onnx est le nouveau modèle (à committer : dvc.lock, reports/, puis dvc push) ;
   refusé : params.yaml, dvc.lock, reports/ et models/ sont restaurés, et l'alias MLflow
   'production' est remis sur l'ancienne version s'il avait bougé.

quick=True : entraînement très court (training.quick_overrides) pour la démo ; le candidat est
alors refusé par les critères de succès, ce qui montre le retour arrière.

Usage : python -m src.pipelines.training [--quick] [--force]
"""
import argparse
import json
import os
import subprocess

import yaml
from prefect import flow, get_run_logger, task

from src.pipelines.common import (
    ROOT,
    add_pending_images,
    dvc,
    load_config,
    pending_images,
    resolve,
    run_cmd,
    status_hooks,
)
from src.pipelines.ingestion import ingestion_flow

METRICS = "reports/metrics.json"
REGISTERED_NAME = "epi-detector"
RESTORED = ["params.yaml", "dvc.lock", "reports", "models/run_id.txt"]   # suivis par Git (cache: false)


def check_criteria(metrics: dict, criteria: dict) -> list[str]:
    """Critères de succès non respectés ; vide si le modèle est acceptable."""
    failures = []
    for key, limit in criteria.get("min", {}).items():
        if key not in metrics:
            failures.append(f"{key} absent")
        elif metrics[key] < limit:
            failures.append(f"{key} = {metrics[key]:.3f} < {limit}")
    for key, limit in criteria.get("max", {}).items():
        if key not in metrics:
            failures.append(f"{key} absent")
        elif metrics[key] > limit:
            failures.append(f"{key} = {metrics[key]:.1f} > {limit}")
    return failures


def decide(candidate: dict, production: dict | None, criteria: dict, metric: str) -> tuple[bool, str]:
    """Le candidat part-il en production ?"""
    failures = check_criteria(candidate, criteria)
    if failures:
        return False, "critères de succès non respectés : " + " ; ".join(failures)
    if production and candidate.get(metric, 0) <= production.get(metric, 0):
        return False, f"{metric} {candidate[metric]:.4f} <= production {production[metric]:.4f}"
    reference = f"{production[metric]:.4f}" if production else "aucun"
    return True, f"{metric} {candidate[metric]:.4f} > production {reference}"


def production_metrics() -> dict | None:
    """reports/metrics.json du dernier commit : les métriques du modèle actuellement en production."""
    try:
        out = subprocess.run(["git", "show", f"HEAD:{METRICS}"], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8", check=True).stdout
        return json.loads(out)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def mlflow_client():
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    from mlflow import MlflowClient
    return MlflowClient()


@task
def production_alias() -> str | None:
    """Version MLflow qui porte l'alias 'production' avant l'entraînement (None si registre injoignable)."""
    try:
        return mlflow_client().get_model_version_by_alias(REGISTERED_NAME, "production").version
    except Exception as err:
        get_run_logger().warning("Model Registry non lu (%s) : l'alias ne pourra pas être restauré", err)
        return None


@task
def apply_overrides(overrides: dict) -> None:
    path = ROOT / "params.yaml"
    params = yaml.safe_load(path.read_text(encoding="utf-8"))
    params["train"].update(overrides)
    path.write_text(yaml.safe_dump(params, sort_keys=False, allow_unicode=True), encoding="utf-8")
    get_run_logger().info("params.yaml (mode démo) : %s", overrides)


@task(retries=2, retry_delay_seconds=60)
def pull_data() -> None:
    """Données et modèles à jour depuis DagsHub (réseau : relancé en cas d'échec)."""
    dvc("pull", "-q")


@task(retries=1, retry_delay_seconds=60)
def repro(timeout_h: float) -> dict:
    dvc("repro", timeout=timeout_h * 3600)
    return json.loads((ROOT / METRICS).read_text(encoding="utf-8"))


@task
def rollback(previous_alias: str | None) -> None:
    """Restaure l'état du dernier commit (paramètres, verrou DVC, rapports, modèles)."""
    run_cmd(["git", "checkout", "--", *RESTORED])
    dvc("checkout", "--force")
    if previous_alias:
        try:
            client = mlflow_client()
            if client.get_model_version_by_alias(REGISTERED_NAME, "production").version != previous_alias:
                client.set_registered_model_alias(REGISTERED_NAME, "production", previous_alias)
                get_run_logger().info("alias 'production' remis sur la version %s", previous_alias)
        except Exception as err:
            get_run_logger().warning("alias MLflow non restauré : %s", err)


@flow(name="epi-training", log_prints=True, **status_hooks("training"))
def training_flow(quick: bool = False, force: bool = False, ingest: bool = True, pull: bool = True) -> dict:
    cfg = load_config()["training"]
    if ingest:
        ingestion_flow()
    pending = pending_images()
    if not force and pending < cfg["min_new_images"]:
        msg = f"{pending} nouvelle(s) image(s) < {cfg['min_new_images']} : pas de ré-entraînement"
        print(msg)
        return {"retrained": False, "reason": msg}

    previous_alias = production_alias()
    production = production_metrics()
    if pull:
        pull_data()
    if quick:
        apply_overrides(cfg["quick_overrides"])
    try:
        candidate = repro(cfg["repro_timeout_h"])
    except Exception:
        rollback(previous_alias)   # dvc repro a échoué : on ne laisse pas un dépôt à moitié modifié
        raise

    criteria = yaml.safe_load((ROOT / "configs/success_criteria.yaml").read_text(encoding="utf-8"))
    promoted, reason = decide(candidate, production, criteria, cfg["metric"])
    if promoted:
        print(f"Nouveau modèle accepté ({reason}). À committer : git add dvc.lock reports params.yaml models "
              "&& git commit, puis dvc push ; redémarrer l'API pour le charger.")
    else:
        print(f"Nouveau modèle refusé ({reason}) : retour au modèle en production.")
        rollback(previous_alias)
    add_pending_images(0)   # les images en attente ont été utilisées
    result = {"retrained": True, "promoted": promoted, "reason": reason,
              cfg["metric"]: candidate.get(cfg["metric"])}
    resolve("reports/last_training.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ré-entraînement orchestré par Prefect")
    parser.add_argument("--quick", action="store_true", help="entraînement de démo (quelques minutes sur CPU)")
    parser.add_argument("--force", action="store_true", help="ré-entraîner même sans nouvelles images")
    parser.add_argument("--no-pull", action="store_true", help="ne pas lancer dvc pull avant")
    args = parser.parse_args()
    training_flow(quick=args.quick, force=args.force, pull=not args.no_pull)
