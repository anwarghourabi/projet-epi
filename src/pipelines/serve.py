"""Déploie les 3 flows (5 déploiements) avec leur planning et attend les runs (planifiés ou lancés depuis l'UI).

    prefect config set PREFECT_API_URL=http://localhost:4200/api   # une seule fois
    docker compose up -d prefect                                    # serveur + UI sur :4200
    python -m src.pipelines.serve

Laisser ce terminal ouvert : c'est lui qui exécute les runs. Plannings dans configs/pipeline.yaml.
"""
from prefect import serve

from src.pipelines.common import load_config
from src.pipelines.ingestion import ingestion_flow
from src.pipelines.monitoring import monitoring_flow
from src.pipelines.training import training_flow


def deployments() -> list:
    cfg = load_config()
    cron = cfg["schedules"]
    return [
        ingestion_flow.to_deployment(name="ingestion-horaire", cron=cron["ingestion"], tags=["epi", "data"]),
        training_flow.to_deployment(name="reentrainement-hebdo", cron=cron["training"], tags=["epi", "train"]),
        monitoring_flow.to_deployment(name="drift-quotidien", cron=cron["monitoring"], tags=["epi", "monitoring"]),
        # Même analyse sur les images reçues par l'API de production (scripts/deploy.py, port 8002)
        monitoring_flow.to_deployment(name="drift-prod", cron=cron["monitoring_prod"],
                                      parameters={"log": cfg["monitoring"]["log_production"]},
                                      tags=["epi", "monitoring", "prod"]),
        # Sans planning : lancé à la main depuis l'UI (bouton Run) pour la démo
        training_flow.to_deployment(name="demo-rapide", parameters={"quick": True, "force": True},
                                    tags=["epi", "demo"]),
    ]


if __name__ == "__main__":
    serve(*deployments())
