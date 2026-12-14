# Architecture MLOps du projet

Détection des EPI sur chantier : un modèle YOLO11s (12 classes), servi par une API FastAPI, déployé en
staging puis en production, surveillé, et ré-entraîné quand les images de production changent.

## Vue d'ensemble

```mermaid
flowchart LR
    subgraph Donnees["Données et expériences"]
        RAW["data/raw<br/>images + labels YOLO"] --> DVC["DVC<br/>clean → split → train → evaluate"]
        DVC <--> DAGS[("DagsHub<br/>stockage DVC")]
        DVC --> MLF[("MLflow DagsHub<br/>runs + Model Registry")]
    end

    subgraph Orchestration["Orchestration (Prefect)"]
        ING["epi-ingestion<br/>validation des nouvelles images"] --> TRN["epi-training<br/>dvc repro + critères de succès"]
        MON["epi-monitoring<br/>drift Evidently"] -->|drift| TRN
    end

    subgraph GitHub["GitHub Actions"]
        CI["ci-tests<br/>ruff + pytest"] --> CD["cd<br/>build → GHCR"]
        CT["ct<br/>ré-entraînement"]
        RB["rollback"]
    end

    subgraph Run["Exécution"]
        GHCR[("GHCR<br/>images sha-xxxxxxx")] --> STG["staging<br/>:8001 / :8091"]
        STG -->|approbation| PRD["production<br/>:8002 / :8082"]
        PRD --> LOG["predictions.jsonl"]
        PRD --> PROM["Prometheus"] --> GRAF["Grafana + alertes"]
    end

    TRN --> DVC
    CD --> GHCR
    RB --> GHCR
    LOG --> MON
    MON -->|repository_dispatch| CT
    CT -->|PR si modèle accepté| CI
    MON --> PROM
```

## Le cycle de vie d'un modèle

1. **Données** : les images annotées sont versionnées par DVC (stockage DagsHub). Les nouvelles images
   passent par `data/incoming/`, sont validées par le flow `epi-ingestion`, puis ajoutées à `data/raw`.
2. **Entraînement** : le pipeline DVC (`dvc.yaml`) enchaîne nettoyage, découpage, entraînement YOLO11s et
   évaluation. Chaque run est suivi dans MLflow (paramètres, métriques, artefacts).
3. **Validation** : le modèle doit respecter les critères de succès (`configs/success_criteria.yaml` :
   mAP50-95 ≥ 0,60, précision ≥ 0,85, rappel ≥ 0,75…) et battre le modèle en production. Sinon, le flow
   `epi-training` restaure l'état précédent.
4. **Enregistrement** : le modèle ONNX est enregistré dans le Model Registry MLflow (`epi-detector`) ;
   l'alias `production` désigne la version en service.
5. **Intégration** : chaque push lance `ci-tests` (lint, tests unitaires, tests d'intégration de l'API,
   flows Prefect, interface Angular) et `docker-build` (toute la pile dans Docker).
6. **Livraison** : `cd` construit l'image de l'API avec le modèle, la publie sur GHCR avec le tag du commit,
   la déploie en staging (smoke test), puis en production après approbation.
7. **Surveillance** : Prometheus lit les métriques des API, Grafana les affiche, les alertes signalent pannes,
   latence, erreurs, drift. Le journal des prédictions alimente l'analyse de drift (Evidently).
8. **Boucle** : un drift détecté déclenche le workflow `ct` sur GitHub et le flow `epi-training` en local.
   Un modèle accepté arrive en pull request ; un modèle refusé ne touche pas la production.
9. **Retour arrière** : `scripts/deploy.py rollback` ou le workflow `rollback` remettent une image précédente ;
   un déploiement qui échoue au smoke test est annulé automatiquement.

## Composants

| Couche | Outil | Fichiers |
| --- | --- | --- |
| Versionnement des données | DVC + DagsHub | `dvc.yaml`, `data/raw.dvc`, `params.yaml` |
| Suivi des expériences | MLflow (DagsHub) | `src/models/train.py`, `src/models/register.py` |
| Modèle | YOLO11s 800 px, export ONNX FP32 | `models/best.onnx` (DVC) |
| API | FastAPI + ONNX Runtime | `backend/app/`, [api.md](api.md), [openapi.json](openapi.json) |
| Interface | Angular + nginx | `frontend/` |
| Conteneurs | Docker, Docker Compose | `backend/Dockerfile`, `docker-compose.yml`, `deploy/` |
| Orchestration | Prefect 3 | `src/pipelines/`, `configs/pipeline.yaml`, [pipelines.md](pipelines.md) |
| CI/CD/CT | GitHub Actions + GHCR | `.github/workflows/`, [cicd.md](cicd.md) |
| Déploiement et rollback | Compose + smoke test | `scripts/deploy.py`, `scripts/smoke_test.py`, [deploiement.md](deploiement.md) |
| Monitoring | Prometheus, Grafana, Pushgateway, Evidently | `monitoring/`, `src/monitoring/`, [monitoring.md](monitoring.md) |

## Environnements

| | dev | staging | production |
| --- | --- | --- | --- |
| Lancement | `docker compose up --build` | `deploy.py deploy --env staging` / workflow `cd` (dev) | `deploy.py` / workflow `cd` (main, après approbation) |
| Image | construite en local | `ghcr.io/anwarghourabi/projet-epi-api:staging` | `…:prod` |
| API / interface | 8000 / 8080 | 8001 / 8091 | 8002 / 8082 |
| Journal | `logs/predictions.jsonl` | `logs/staging/` | `logs/production/` |
| Drift | `drift-quotidien` | | `drift-prod` |

## Choix techniques

- **ONNX plutôt que PyTorch dans l'API** : image plus légère (pas de torch), inférence CPU de 384 ms,
  même précision (mAP50-95 0,628 contre 0,629).
- **Le modèle dans l'image** : une image `sha-xxxxxxx` contient un modèle précis ; revenir à une image,
  c'est revenir au modèle qui allait avec. Pas de téléchargement au démarrage, pas de secret dans le conteneur.
- **Flows Prefect sur la machine hôte** : c'est elle qui a les données, le cache DVC et Git. Le serveur
  Prefect (UI, historique) tourne dans Docker.
- **CT léger sur GitHub** : les runners n'ont pas de GPU ; le mode `quick` vérifie toute la chaîne
  (entraînement, évaluation, refus) en quelques minutes. Un runner GPU (`vars.CT_RUNNER`) permet un vrai
  ré-entraînement.
- **Prefect dans un environnement à part** : Prefect 3.9 impose `fastapi<0.151`, l'API utilise 0.162 ;
  `requirements-pipelines.txt` et un job CI dédié évitent le conflit.
