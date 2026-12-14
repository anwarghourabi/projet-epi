# Monitoring du modèle en production

## Vue d'ensemble

```
Interface / client ──► API FastAPI ──► logs/predictions.jsonl ──► src/monitoring/drift.py (Evidently)
                          │                                              │
                          ▼ GET /metrics (toutes les 15 s)               ▼ push (scores de drift)
                      Prometheus ◄──────────────────────────────── Pushgateway
                          │  règles d'alerte (monitoring/prometheus/alerts.yml)
                          ▼
                       Grafana (tableau de bord « EPI : monitoring de l'API et du modèle »)
```

| Service | Adresse | Rôle |
| --- | --- | --- |
| API | http://localhost:8000/metrics | Métriques au format Prometheus |
| Prometheus | http://localhost:9090 | Stocke les métriques, évalue les alertes (onglet *Alerts*) |
| Pushgateway | http://localhost:9091 | Reçoit les scores de drift calculés hors de l'API |
| Grafana | http://localhost:3000 (admin / admin) | Tableau de bord, ouvert par défaut |

## Logging structuré

Chaque appel à `/predict` ou `/predict/visualize` écrit une ligne JSON dans `logs/predictions.jsonl`
(rotation à 10 Mo, 5 fichiers gardés). Exemple :

```json
{"timestamp": "2026-12-14T12:13:37.434+00:00", "request_id": "30d382e83e44", "route": "/predict", "status": 200,
 "filename": "chantier.jpg", "model_version": "68c0b4affabb", "latency_ms": 384.2, "width": 2048, "height": 1360,
 "brightness": 118.0, "contrast": 61.3, "sharpness": 1208.3, "n_detections": 16,
 "counts": {"Person": 4, "helmet": 3, "no_helmet": 1}, "mean_confidence": 0.71,
 "alerts": {"no_helmet": 1}, "compliant": false}
```

Les erreurs (image invalide, fichier vide, modèle absent) sont aussi journalisées avec leur statut et leur message.
L'identifiant `request_id` est renvoyé dans l'en-tête `X-Request-Id` pour retrouver une requête dans le journal.

## Métriques Prometheus

| Métrique | Type | Sens |
| --- | --- | --- |
| `epi_requests_total{route, status}` | compteur | requêtes de prédiction par statut HTTP |
| `epi_inference_latency_seconds` | histogramme | temps d'inférence du modèle |
| `epi_request_latency_seconds{route}` | histogramme | temps total de la requête |
| `epi_detections_total{class_name}` | compteur | objets détectés par classe |
| `epi_missing_ppe_total{class_name}` | compteur | EPI manquants détectés (indicateur métier) |
| `epi_noncompliant_images_total` | compteur | images avec au moins un EPI manquant |
| `epi_detection_confidence` | histogramme | confiance des détections (signe de dégradation si elle baisse) |
| `epi_image_brightness` | histogramme | luminosité des images reçues |
| `epi_model_loaded`, `epi_model_info{version}` | jauges | état et version du modèle servi |
| `epi_drift_score{feature}`, `epi_data_drift_detected` | jauges | résultats de la détection de drift (Pushgateway) |

## Détection de drift

On ne connaît pas les vraies réponses en production : on surveille donc **les entrées** (drift des données) et
**les sorties** (drift des prédictions).

- **Référence** : `reports/eda_reference.json`, calculé par `notebooks/eda.ipynb` sur les 800 images d'entraînement.
- **Drift des données** : luminosité, contraste et netteté des images, comparés par la distance de Wasserstein
  (normalisée par l'écart-type de la référence). Seuil : 0,3.
- **Drift des prédictions** : répartition des classes détectées comparée à celle des boîtes d'entraînement,
  par la distance de Jensen-Shannon. Seuil : 0,1.
- **Drift global** : au moins la moitié des 4 mesures dépassent leur seuil. Il faut au moins 50 images.

Les seuils ont été choisis par simulation : avec 50 à 100 images tirées de la même distribution que la référence,
aucun drift global n'a été signalé sur 30 essais ; des images 40 % plus sombres et moins contrastées l'ont bien déclenché.

```powershell
python -m src.monitoring.drift --pushgateway localhost:9091
```

Sorties : `reports/drift_report.html` (rapport Evidently à ouvrir dans le navigateur), `reports/drift.json`
(résumé), et les jauges `epi_drift_*` dans Prometheus.

## Alertes

| Alerte | Condition | Gravité |
| --- | --- | --- |
| `EpiApiDown` | Prometheus ne lit plus /metrics depuis 1 min | critique |
| `EpiModelNotLoaded` | modèle absent depuis 1 min | critique |
| `EpiHighLatency` | latence p95 > 1 s pendant 5 min | avertissement |
| `EpiHighErrorRate` | plus de 5 % de requêtes en erreur pendant 5 min | avertissement |
| `EpiDataDrift` | drift global détecté | avertissement |
| `EpiLowConfidence` | confiance moyenne < 0,5 pendant 15 min | avertissement |
| `EpiManyMissingPPE` | plus de 20 EPI manquants en 10 min | information (métier) |
| `EpiPipelineFailed` | dernier run d'un flow Prefect en échec | critique |
| `EpiDriftCheckStale` | aucune analyse de drift depuis 2 jours | avertissement |
| `EpiEnvironmentDown` | API staging ou production déployée qui ne répond plus depuis 1 min | critique |
| `EpiDeploymentRolledBack` | déploiement annulé par le smoke test (rollback automatique) | avertissement |
| `EpiStagingProdMismatch` | staging et production sur des versions différentes depuis 24 h | information |

Prometheus lit les trois API (`dev`, `staging`, `production`) et leur ajoute un label `env` : les alertes de
service sont calculées par environnement, et le filtre **Environnement** de Grafana s'applique aux panneaux
de l'API. `EpiApiDown` ne concerne que l'API de dev ; staging et production ont `EpiEnvironmentDown`, active
seulement quand l'environnement a été déployé par `scripts/deploy.py` (voir [deploiement.md](deploiement.md)).

Elles sont visibles sur http://localhost:9090/alerts et dans le tableau « Alertes actives » de Grafana.

## Procédure de réentraînement

1. **Déclencheur** : alerte `EpiDataDrift` ou `EpiLowConfidence`, ou nouvelles images annotées disponibles.
2. **Diagnostic** : ouvrir `reports/drift_report.html` pour voir quelle caractéristique a changé
   (ex. images plus sombres = chantier filmé la nuit).
3. **Données** : annoter des images représentatives de la nouvelle situation, les ajouter à `data/raw/`,
   puis `dvc add data/raw` et `git commit`.
4. **Entraînement** : `dvc repro` (sur Colab ou avec `Dockerfile.train`). Le run est suivi dans MLflow.
5. **Validation** : l'étape `evaluate` ne promeut le nouveau modèle en *Production* que s'il fait mieux que
   l'actuel sur le test ; `tests/test_success_criteria.py` vérifie les seuils minimaux.
6. **Déploiement** : `dvc push`, `git push` ; le workflow `cd` reconstruit l'image et la déploie en staging puis en
   production. En cas de problème : `python scripts/deploy.py rollback --env production`.
7. **Suivi** : vérifier dans Grafana que la confiance remonte et que le drift disparaît.

Les étapes 3 à 5 sont automatisées par les flows Prefect (`epi-ingestion`, `epi-training`, `epi-monitoring`) :
voir [pipelines.md](pipelines.md). Le déploiement (étape 6) est fait par GitHub Actions ([cicd.md](cicd.md)).
Le drift de la production est analysé chaque jour par le déploiement Prefect `drift-prod`.

## Démonstration

```powershell
docker compose up -d --build
python scripts/simulate_traffic.py -n 100                    # trafic normal
python -m src.monitoring.drift --pushgateway localhost:9091  # -> pas de drift
python scripts/simulate_traffic.py -n 100 --darken 0.5       # chantier « de nuit »
python -m src.monitoring.drift --last 100 --pushgateway localhost:9091   # -> drift, alerte EpiDataDrift
python scripts/simulate_traffic.py -n 60 --errors 0.3        # fichiers invalides -> EpiHighErrorRate (après 5 min)
```
