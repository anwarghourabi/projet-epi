# Détection des EPI sur chantier (YOLO11 + MLOps)

Projet de fin de module Deep Learning Avancé : industrialisation Vision & MLOps.
Binôme : Anwar Ghourabi et Ghada Lajnef.

Le modèle détecte sur une image de chantier 12 classes : les équipements de protection portés
(`helmet`, `vest`, `gloves`, `goggles`, `boots`), leur absence (`no_helmet`, `no_vest`, `no_gloves`,
`no_goggle`, `no_boots`), ainsi que `Person` et `forklift`. Une API FastAPI sert le modèle exporté en ONNX.

| Élément | Lien |
| --- | --- |
| Code | https://github.com/anwarghourabi/projet-epi |
| Données et modèles (DVC) | https://dagshub.com/ghourabianwar7/projet-epi |
| Suivi MLflow | https://dagshub.com/ghourabianwar7/projet-epi.mlflow |
| Modèle enregistré | `epi-detector` (alias `production`) dans le Model Registry MLflow |

## Documentation

| Document | Contenu |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | schéma d'ensemble, cycle de vie du modèle, composants, choix techniques |
| [docs/api.md](docs/api.md) | routes, exemples, erreurs, configuration ([openapi.json](docs/openapi.json)) |
| [docs/pipelines.md](docs/pipelines.md) | flows Prefect : ingestion, entraînement, surveillance du drift |
| [docs/cicd.md](docs/cicd.md) | workflows GitHub Actions, environnements, mise en place |
| [docs/deploiement.md](docs/deploiement.md) | déploiement, registry, rollback |
| [docs/monitoring.md](docs/monitoring.md) | métriques, drift, alertes, procédure de réentraînement |
| [docs/rapport-monitoring.md](docs/rapport-monitoring.md) | seuils retenus et résultats des tests de panne et de drift |
| [docs/demo.md](docs/demo.md) | scénario de démonstration |

## Objectif métier et critères de succès

**Problème** : sur un chantier, repérer automatiquement sur une photo les ouvriers à qui il manque un EPI,
pour qu'un responsable sécurité puisse réagir. Une absence ratée (faux négatif) est plus grave qu'une fausse alerte.

Critères de succès, vérifiés automatiquement par `tests/test_success_criteria.py` à partir de `reports/metrics.json`
(seuils dans `configs/success_criteria.yaml`) :

| Métrique (jeu de test) | Seuil | Actuel |
| --- | --- | --- |
| mAP@[.5:.95] (métrique principale) | ≥ 0,60 | 0,629 |
| mAP@0.5 | ≥ 0,80 | 0,846 |
| Précision (peu de fausses alertes) | ≥ 0,85 | 0,895 |
| Rappel (peu d'EPI manquants oubliés) | ≥ 0,75 | 0,802 |
| mAP@[.5:.95] après export ONNX | ≥ 0,60 | 0,628 |
| Latence ONNX FP32 sur CPU | ≤ 1 000 ms | 384 ms |

## Résultats actuels

| Run MLflow | Modèle | Image | mAP@0.5 (val) | mAP@[.5:.95] (val) |
| --- | --- | --- | --- | --- |
| baseline-yolo11n | YOLO11n | 640 px | 0,808 | 0,590 |
| yolo11s | YOLO11s | 640 px | 0,838 | 0,622 |
| yolo11s-mixup | YOLO11s + mixup 0,2 | 640 px | 0,835 | 0,622 |
| **yolo11s-800** | **YOLO11s** | **800 px** | **0,865** | **0,646** |

Modèle retenu (yolo11s-800) sur le jeu de **test** : mAP@0.5 = 0,846, mAP@[.5:.95] = 0,629.
Export ONNX FP32 : 0,628 (38 Mo) ; ONNX INT8 : 0,625 (10 Mo, mais plus lent sur CPU).

## Structure

```
data/              raw/ (versionné par DVC), clean/ et processed/ (sorties du pipeline)
src/data/          clean.py (nettoyage), split.py (split 80/10/10 sans fuite, pHash), dataset.py
src/models/        architecture.py, train.py (MLflow), evaluate.py (test + ONNX + INT8), register.py
models/            best.pt, best.onnx, best_int8.onnx (récupérés avec dvc pull, pas dans Git)
reports/           métriques JSON du pipeline (clean, split, train, metrics)
backend/app/       API FastAPI : main.py (routes), inference.py (ONNX Runtime + NMS), schemas.py
backend/tests/     tests de l'API (faux modèle ONNX, pas besoin des données)
backend/Dockerfile image Docker multi-stage de l'API
frontend/          interface Angular (Dockerfile + nginx)
docker-compose.yml API, interface, Prometheus, Pushgateway, Grafana, serveur Prefect
.github/workflows/ ci-tests.yml, docker-build.yml, cd.yml, ct.yml
tests/             tests des composants ML : nettoyage, split, sur-échantillonnage, modèle ONNX, critères de succès
notebooks/         eda.ipynb (analyse exploratoire), train_colab.ipynb (entraînement GPU sur Google Colab)
monitoring/        configuration Prometheus (alertes) et Grafana (tableau de bord)
src/monitoring/    drift.py (détection de drift avec Evidently)
src/pipelines/     flows Prefect : ingestion.py, training.py, monitoring.py, serve.py (plannings)
scripts/           simulate_traffic.py (trafic de démonstration), smoke_test.py (vérification après déploiement),
                   deploy.py (déploiement et rollback), model_registry.py (alias MLflow),
                   export_openapi.py (docs/openapi.json)
deploy/            docker-compose.yml + staging.env / prod.env (déploiement des images GHCR)
docs/              architecture, API (openapi.json), pipelines, CI/CD, déploiement, monitoring, démo
configs/           api.yaml (réglages de l'API), success_criteria.yaml (seuils du modèle), pipeline.yaml (flows Prefect)
Dockerfile.train   image d'entraînement qui rejoue `dvc repro` (+ docker/train-entrypoint.sh)
dvc.yaml           pipeline clean -> split -> train -> evaluate
params.yaml        tous les paramètres (split, entraînement, évaluation)
```

## Installation sur une nouvelle machine (Windows / PowerShell)

Prérequis : **Git**, **Python 3.11 ou plus récent** (`python --version`), et un accès collaborateur
au dépôt GitHub **et** au dépôt DagsHub (à demander au propriétaire : *Settings → Collaborators* sur chacun).

### 1. Cloner le code et se présenter à Git

```powershell
cd D:\projets
git clone https://github.com/anwarghourabi/projet-epi.git
cd projet-epi
git config user.name "Prénom Nom"
git config user.email "email-du-compte-github@exemple.com"
```

Utilisez **votre** nom et l'email de **votre** compte GitHub : c'est ce qui attribue vos commits.

### 2. Créer l'environnement Python

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell refuse d'activer le venv : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, puis recommencez.
Sur Linux/Mac : `source .venv/bin/activate`.

### 3. Connecter DVC à DagsHub et récupérer les données et le modèle

Sur DagsHub : avatar → *Your Settings* → *Tokens* → copier votre token. Puis :

```powershell
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <votre_utilisateur_dagshub>
dvc remote modify origin --local password <votre_token_dagshub>
dvc pull
```

`--local` écrit les identifiants dans `.dvc/config.local`, qui n'est **jamais** envoyé sur GitHub.
`dvc pull` télécharge environ 650 Mo (images, labels, poids, modèles ONNX). Pour l'API seule,
`dvc pull models/best.onnx` suffit (38 Mo).

### 4. Vérifier que tout fonctionne

```powershell
pytest -q                                   # tests des composants ML et de l'API
uvicorn backend.app.main:app --reload       # lance l'API
```

Ouvrez http://localhost:8000/docs : `GET /health` doit répondre `"model_loaded": true`.
Testez `POST /predict` avec une image de `data\processed\images\test\`.

## Branches Git

| Branche | Rôle |
| --- | --- |
| `main` | version stable, ce qui est déployé ; on n'y pousse pas directement |
| `dev` | intégration : chaque nouvelle fonctionnalité y arrive par pull request |
| `feature/<nom>` | une branche par tâche (ex. `feature/monitoring`), créée depuis `dev` |

```powershell
git switch dev ; git pull
git switch -c feature/ma-tache        # travailler, commit
git push -u origin feature/ma-tache   # puis ouvrir une pull request vers dev sur GitHub
```

Quand `dev` est stable, une pull request `dev` → `main` publie la nouvelle version.
La CI (`ci-tests.yml`) tourne sur chaque pull request : on ne fusionne que si elle est verte.
Un push sur `dev` déploie en staging ; la fusion dans `main` déploie en production après validation (`cd.yml`).

## Analyse exploratoire des données

`notebooks/eda.ipynb` (après `dvc pull data/processed`) : répartition des 12 classes, taille des boîtes,
objets par image, luminosité / contraste / netteté des images et exemples annotés. Il écrit ses graphiques dans
`reports/eda/` et `reports/eda_reference.json`, la référence qui servira à détecter le drift en production.

## Reproduire l'entraînement

### Pipeline de données

```powershell
dvc repro split          # nettoyage puis split 800 / 100 / 100
dvc metrics show
```

### Entraînement suivi dans MLflow (GPU : Google Colab)

Le notebook `notebooks/train_colab.ipynb` enchaîne toutes les étapes sur Colab (secrets `DAGSHUB_USER`,
`DAGSHUB_TOKEN`, `GITHUB_TOKEN`). En ligne de commande, avec un GPU NVIDIA :

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/ghourabianwar7/projet-epi.mlflow
export MLFLOW_TRACKING_USERNAME=<utilisateur_dagshub>
export MLFLOW_TRACKING_PASSWORD=<token_dagshub>

python src/models/train.py --variant n --run-name baseline-yolo11n --epochs 50
python src/models/train.py --variant s --run-name yolo11s --epochs 50
python src/models/train.py --variant s --run-name yolo11s-mixup --epochs 50 --mixup 0.2
python src/models/train.py --variant s --run-name yolo11s-800 --epochs 50 --imgsz 800 --batch 8
```

Sans ces variables, MLflow écrit en local dans `mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

### Entraînement dans Docker (sans Colab)

`Dockerfile.train` fige l'environnement d'entraînement et rejoue tout le pipeline DVC.
Créez d'abord un fichier `.env.train` (jamais commité) :

```
DAGSHUB_USER=<votre_utilisateur_dagshub>
DAGSHUB_TOKEN=<votre_token_dagshub>
MLFLOW_TRACKING_URI=https://dagshub.com/ghourabianwar7/projet-epi.mlflow
```

```powershell
docker build -f Dockerfile.train -t epi-train .
docker run --rm --env-file .env.train -e EPOCHS=1 -e FRACTION=0.1 epi-train   # essai rapide sur CPU
docker run --rm --gpus all --env-file .env.train epi-train                   # entraînement complet (GPU NVIDIA)
```

### Pourquoi pas de validation croisée

Une validation croisée en k plis demanderait k entraînements de 20 à 40 minutes sur GPU. Nous utilisons à la place
un découpage fixe train / val / test (800 / 100 / 100) **par groupes pHash**, pour qu'aucune image quasi identique ne
soit à la fois en entraînement et en évaluation, avec une graine fixe (42) pour que le découpage soit reproductible.
Le jeu de test n'est utilisé qu'une fois par modèle candidat. L'écart faible entre validation (0,646) et test (0,629)
montre que cette estimation est fiable.

### Version finale : évaluation, export ONNX et Model Registry

La configuration gagnante est dans `params.yaml` (section `train`), puis :

```bash
dvc repro evaluate       # évalue sur le test, exporte ONNX FP32 + INT8, enregistre au Model Registry
dvc push                 # envoie poids et modèles sur DagsHub
```

## API FastAPI

| Route | Méthode | Rôle |
| --- | --- | --- |
| `/health` | GET | état du service, modèle chargé, version, GPU |
| `/model/metadata` | GET | architecture, classes, seuils, métriques de test |
| `/predict` | POST | boîtes, alertes (EPI manquants), conformité, latence serveur |
| `/predict/visualize` | POST | image JPEG annotée |

Erreurs : 400 si le fichier n'est pas une image, 503 si le modèle n'est pas chargé.
Réglages par variables d'environnement : `MODEL_PATH`, `METRICS_PATH`, `CONF_THRESHOLD`, `IOU_THRESHOLD`,
`CONFLICT_IOU`, `MAX_UPLOAD_MB`, `CORS_ORIGINS`.

Exemple : `curl.exe -F "file=@photo.jpg" http://localhost:8000/predict`

### Docker

API seule :

```powershell
dvc pull models/best.onnx
docker build -f backend/Dockerfile -t epi-api .
docker run --rm -p 8000:8000 epi-api
```

API + interface web avec Docker Compose :

```powershell
dvc pull models/best.onnx
docker compose up --build
```

Interface : http://localhost:8080 · API : http://localhost:8000/docs. Dans l'image, nginx sert l'interface Angular
et relaie `/api/...` vers le conteneur de l'API. Arrêt : `docker compose down`.

## Monitoring (Prometheus, Grafana, Evidently)

`docker compose up -d --build` lance aussi Prometheus (http://localhost:9090), la Pushgateway et Grafana
(http://localhost:3000, admin / admin), avec un tableau de bord et des règles d'alerte déjà configurés.

- L'API expose ses métriques sur `/metrics` et journalise chaque prédiction en JSON dans `logs/predictions.jsonl`.
- `python -m src.monitoring.drift --pushgateway localhost:9091` compare les images reçues à celles de
  l'entraînement avec Evidently et écrit `reports/drift_report.html`.
- `python scripts/simulate_traffic.py` envoie des images de test à l'API (options `--darken`, `--errors` pour
  simuler un drift ou des erreurs).

Détails, seuils, alertes et procédure de réentraînement : [docs/monitoring.md](docs/monitoring.md).

## Orchestration (Prefect)

Trois flows Prefect enchaînent les étapes du cycle de vie du modèle :

| Flow | Planning | Rôle |
| --- | --- | --- |
| `epi-ingestion` | toutes les heures | valide les nouvelles images de `data/incoming/`, les ajoute à `data/raw`, `dvc add` |
| `epi-training` | dimanche 2 h | ingestion, `dvc repro`, critères de succès, promotion ou retour à l'ancien modèle |
| `epi-monitoring` | tous les jours 6 h | drift Evidently, scores vers Grafana, ré-entraînement si drift |

```powershell
prefect config set PREFECT_API_URL=http://localhost:4200/api   # une seule fois
docker compose up -d prefect pushgateway                       # UI Prefect : http://localhost:4200
python -m src.pipelines.serve                                  # exécute les runs planifiés (laisser ouvert)
```

Démo : dans l'UI, déploiement `epi-training/demo-rapide`, bouton **Run** (entraînement d'une époque, rejeté par
les critères de succès, puis retour automatique au modèle en production). Détails : [docs/pipelines.md](docs/pipelines.md).

## Interface web (Angular)

Voir `frontend/README.md`. En développement : `cd frontend`, `npm install`, `npm start` (http://localhost:4200),
avec l'API lancée par uvicorn. Prérequis : Node.js 22.14 ou plus récent. Le serveur de développement Angular
et l'UI Prefect utilisent tous deux le port 4200 : ne pas lancer les deux en même temps.

## CI/CD/CT (GitHub Actions)

| Workflow | Déclencheur | Rôle |
| --- | --- | --- |
| `ci-tests.yml` | push sur main ou dev, pull request | **CI** : lint `ruff`, tests unitaires ML + API, tests d'intégration (contrat des réponses, latence), flows Prefect, interface Angular |
| `docker-build.yml` | push sur main ou dev, ou manuel | build des images et lancement de toute la pile (API, interface, Prometheus, Grafana, Prefect) |
| `cd.yml` | push sur dev ou main | **CD** : images publiées sur GHCR (`ghcr.io/anwarghourabi/projet-epi-api`), déploiement **staging** + smoke test, puis **production** après validation manuelle (main seulement) |
| `ct.yml` | `data/raw.dvc` modifié sur dev, drift signalé par Prefect, ou manuel | **CT** : flow `epi-training` ; modèle accepté = pull request avec le nouveau `dvc.lock` |
| `rollback.yml` | manuel | remet une version `sha-xxxxxxx` déjà publiée en staging ou en production (smoke test, puis tags déplacés) |

Trois environnements : **dev** (`docker-compose.yml`, build local, ports 8000/8080), **staging** (image `:staging`,
`deploy/staging.env`, ports 8001/8091) et **production** (image `:prod`, `deploy/prod.env`, ports 8002/8082).
`GET /health` indique l'environnement et le commit de l'image.

Secrets du dépôt : `DAGSHUB_USER`, `DAGSHUB_TOKEN`. Mise en place et détails : [docs/cicd.md](docs/cicd.md).

## Déploiement et rollback

`scripts/deploy.py` déploie une image GHCR en staging ou en production, la vérifie avec le smoke test et
revient automatiquement à la version précédente si elle échoue. Un retour arrière manuel tient en une commande :

```powershell
python scripts/deploy.py versions                      # versions publiées
python scripts/deploy.py status                        # version servie par staging et production
python scripts/deploy.py rollback --env production     # ou --to sha-xxxxxxx
python scripts/model_registry.py list                  # versions MLflow et alias production
```

Prometheus et Grafana suivent aussi staging et production (filtre **Environnement**, ligne **Déploiements**),
avec des alertes si une API déployée tombe ou si un déploiement est annulé. Détails : [docs/deploiement.md](docs/deploiement.md).
