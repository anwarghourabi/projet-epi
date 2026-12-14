# Déploiement, registry et rollback

## Vue d'ensemble

```
            GitHub Actions (cd.yml)                         GitHub Container Registry (GHCR)
 push ──► build ──► images sha-xxxxxxx ───────────────►  projet-epi-api:sha-2a889bf  ◄── :prod, :latest
                                                         projet-epi-api:sha-931e053  ◄── :staging
                                                         projet-epi-api:sha-57126e3
                                                                   │
                           scripts/deploy.py (ou rollback.yml)     │  docker compose pull + up --wait
                                                                   ▼
            staging  : API :8001, interface :8091      production : API :8002, interface :8082
                           │ smoke test ; échec = rollback automatique │
                           ▼                                          ▼
            logs/deployments/<env>.jsonl  +  Pushgateway ──► Prometheus ──► Grafana (ligne « Déploiements »)

 MLflow Model Registry : modèle epi-detector, alias « production » = version officielle du modèle servi
```

Deux registries, deux rôles :

| Registry | Contenu | Version | Qui l'écrit |
| --- | --- | --- | --- |
| GHCR (images Docker) | API + modèle ONNX embarqué, interface | `sha-xxxxxxx` (commit Git) | workflow `cd` |
| MLflow Model Registry | modèle `epi-detector`, ses métriques et son run | `1, 2, 3…` + alias `production`, `staging` | `src/models/register.py` (stage DVC), flow d'entraînement |

Le modèle servi est **dans l'image** (`models/best.onnx` récupéré par DVC au build). Revenir à un ancien
modèle en service, c'est donc redéployer l'image du commit qui le contenait. L'alias MLflow garde la trace
officielle de la version en production : on le déplace en même temps.

## Stratégie de déploiement

1. **Images immuables.** Chaque commit produit `sha-xxxxxxx` ; ce tag ne change jamais. `:staging`, `:prod` et
   `:latest` sont des étiquettes mobiles posées sur une image déjà testée.
2. **Même image partout.** L'image testée en staging est celle qui part en prod (pas de rebuild) ; seule la
   configuration change (`deploy/staging.env`, `deploy/prod.env`).
3. **Vérification après chaque mise en service.** `scripts/smoke_test.py` contrôle `/health` (modèle chargé,
   environnement, version), `/model/metadata`, le contrat de `/predict`, la latence p95 et `/metrics`.
4. **Rollback automatique.** Si la nouvelle version ne passe pas le smoke test, `deploy.py` relance la version
   qui tournait juste avant. L'environnement n'est jamais laissé cassé.
5. **Validation humaine pour la prod.** Dans GitHub, l'environnement `production` exige un reviewer
   (déploiement par `cd` comme rollback par `rollback`).

## Commandes (sur ta machine)

Prérequis : Docker Desktop lancé, le venv du projet activé (le smoke test utilise `httpx` et `pillow`).

```powershell
python scripts/deploy.py versions                                  # versions publiées et où pointent :staging/:prod
python scripts/deploy.py status                                    # ce qui tourne dans chaque environnement
python scripts/deploy.py deploy   --env staging    --tag sha-931e053
python scripts/deploy.py deploy   --env production --tag sha-2a889bf
python scripts/deploy.py rollback --env production                 # version précédente du journal
python scripts/deploy.py rollback --env production --to sha-931e053
python scripts/deploy.py history  --env production
python scripts/deploy.py stop     --env staging
```

`deploy` : `docker compose pull`, `up -d --wait`, smoke test. En cas d'échec, rollback automatique et code
de sortie 1. Chaque action est ajoutée à `logs/deployments/<env>.jsonl` (non versionné) et poussée vers la
Pushgateway (`PUSHGATEWAY`, défaut `localhost:9091` ; `$env:PUSHGATEWAY=""` pour désactiver).

`rollback` sans `--to` prend la dernière version déployée avec succès, différente de celle en service. Le
journal ne connaît que ce que `deploy.py` a lancé : la première fois, donne la version avec `--to`.

## Rollback depuis GitHub

**Actions → rollback → Run workflow** : choisir l'environnement et la version (`sha-xxxxxxx`).
Le workflow vérifie que l'image existe sur GHCR, la relance sur le runner, passe le smoke test, puis déplace
`:prod` et `:latest` (ou `:staging`) sur cette version. Le résumé du run indique la version d'avant et
celle d'après. En production, il attend l'approbation du reviewer.

## Model Registry MLflow

```powershell
python scripts/model_registry.py list                    # versions, mAP50-95 test, alias
python scripts/model_registry.py promote --version 3     # alias production -> v3
python scripts/model_registry.py rollback                # production -> version précédente
python scripts/model_registry.py rollback --to 1
```

Le registre est celui de `MLFLOW_TRACKING_URI` (DagsHub si la variable est définie), sinon `mlflow.db`.
Chaque changement d'alias ajoute les tags `promoted_at` et `promoted_from` à la version : l'historique
reste lisible dans l'UI MLflow.

## Monitoring de staging et de la production

- **Prometheus** lit `/metrics` des trois API, avec un label `env` : `dev` (compose du dépôt, `api:8000`),
  `staging` et `production` (`host.docker.internal:8001` et `:8002`).
- **Grafana** : le filtre **Environnement** en haut du tableau de bord s'applique à tous les panneaux de l'API.
  La ligne **Déploiements** montre les API en ligne, la version servie et la dernière action (déploiement,
  rollback, rollback automatique), l'âge du dernier déploiement, le trafic et la latence p95 par environnement.
- **Alertes** (`monitoring/prometheus/alerts.yml`, groupe `epi-deploiement`) :

| Alerte | Déclenchement |
| --- | --- |
| `EpiEnvironmentDown` | l'API staging ou prod déployée ne répond plus depuis 1 min |
| `EpiDeploymentRolledBack` | une nouvelle version a échoué au smoke test et a été annulée |
| `EpiStagingProdMismatch` | staging et prod servent des versions différentes depuis 24 h (info) |

  Les alertes de service (latence, erreurs, confiance, EPI manquants) sont calculées par environnement.
- **Drift de la production** : le déploiement Prefect `drift-prod` (tous les jours à 6 h 30) analyse
  `logs/production/predictions.jsonl`, le journal écrit par l'API de prod. Un drift déclenche le CT comme en M2/M3.

## Scénario de démonstration

1. `python scripts/deploy.py versions` : les trois versions publiées.
2. `python scripts/deploy.py deploy --env production --tag sha-931e053`, puis
   `python scripts/deploy.py deploy --env production --tag sha-2a889bf` : deux versions dans le journal.
3. `python scripts/deploy.py rollback --env production` : retour sur `sha-931e053`, smoke test OK.
4. Grafana, ligne **Déploiements** : la version servie et l'action « rollback ».
5. Arrêter l'API prod (`docker stop epi-prod-api-1`) : `EpiEnvironmentDown` s'allume après 1 min ;
   `python scripts/deploy.py rollback --env production --to sha-2a889bf` remet le service en ligne.
6. Dans GitHub, **Actions → rollback** sur `production` : approbation, puis `:prod` pointe sur l'ancienne image.
