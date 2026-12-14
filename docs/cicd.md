# CI/CD/CT avec GitHub Actions

## Vue d'ensemble

```
 push sur dev ──► ci-tests ──► lint ruff, tests unitaires, tests d'intégration, flows Prefect, interface
              ├─► docker-build ► toute la pile docker compose démarre et répond
              └─► cd ─────────► build ─► GHCR :sha-xxxxxxx ─► staging (:staging) + smoke test

 PR dev → main, fusion ─► cd ─► build ─► staging + smoke test ─► [validation humaine] ─► production (:prod, :latest)

 data/raw.dvc modifié sur dev ─┐
 drift détecté par Prefect ────┼─► ct ─► flow epi-training ─► accepté : PR « nouveau modèle » vers dev
 lancement manuel ─────────────┘                            └► refusé : retour à l'ancien modèle
```

## CI : `ci-tests.yml`

| Job | Contenu |
| --- | --- |
| Lint Python (ruff) | `ruff check .` avec les règles de `ruff.toml` (erreurs Python, style, ordre des imports) |
| Tests Python (ML + API) | tests unitaires (nettoyage, split, critères de succès, drift, API) et **tests d'intégration** `backend/tests/test_integration.py` : contrat JSON de `/predict`, routes documentées dans OpenAPI, en-têtes, **latence p95 < 1 s**, environnement lu depuis les variables |
| Tests pipelines Prefect | `tests/test_pipelines.py` dans un environnement séparé (`requirements-pipelines.txt`) |
| Interface | lint, tests et build Angular |

## CD : `cd.yml`

1. **Build** : `dvc pull models/best.onnx`, construction des images API et interface, publication sur
   GitHub Container Registry avec le tag du commit : `ghcr.io/anwarghourabi/projet-epi-api:sha-xxxxxxx`.
   Le commit est aussi inscrit dans l'image (`APP_VERSION`, visible dans `GET /health`).
2. **Staging** : le runner lance l'image publiée avec `deploy/docker-compose.yml` et `deploy/staging.env`,
   puis `scripts/smoke_test.py` vérifie : modèle chargé, environnement `staging`, bonne version, métadonnées,
   contrat de `/predict`, latence p95, `/metrics`. Si tout passe, l'image reçoit le tag `:staging`.
3. **Production** (branche main seulement) : le job attend l'approbation d'un relecteur de l'environnement
   GitHub `production`, refait le smoke test avec `deploy/prod.env`, puis donne les tags `:prod` et `:latest`.

Le tag `:staging` ou `:prod` désigne la version en service. Revenir en arrière consiste à redéployer un
ancien tag `sha-xxxxxxx` : workflow `rollback` ou `python scripts/deploy.py rollback` (voir [deploiement.md](deploiement.md)).

## Environnements

| | dev | staging | production |
| --- | --- | --- | --- |
| Lancement | `docker compose up --build` | `docker compose -f deploy/docker-compose.yml --env-file deploy/staging.env -p epi-staging up -d` | idem avec `deploy/prod.env -p epi-prod` |
| Image | construite en local | `:staging` (dernier push sur dev) | `:prod` (main, validé) |
| Ports API / interface | 8000 / 8080 | 8001 / 8091 | 8002 / 8082 |
| `APP_ENV` | dev | staging | production |
| Journal des prédictions | `logs/` | `logs/staging/` | `logs/production/` |

Les fichiers `deploy/*.env` ne contiennent aucun secret. Les seuils de l'API peuvent différer par environnement
(ex. `CONF_THRESHOLD`).

## CT : `ct.yml`

Le job lance `python -m src.pipelines.training --force` : le même flow Prefect qu'en local (dvc repro, critères de
succès, comparaison avec la production, retour arrière si refusé). Si le modèle est accepté, les poids sont
envoyés sur DagsHub (`dvc push`) et une pull request vers dev contient le nouveau `dvc.lock` et `reports/`.
Une fois fusionnée jusqu'à main, le workflow CD déploie l'image avec ce modèle.

Les runners GitHub n'ont pas de GPU : un entraînement complet (YOLO11s, 800 px) y dépasserait la limite de 6 h.
Les déclenchements automatiques font donc par défaut un entraînement court (`--quick`) qui montre toute la chaîne.
Pour un vrai ré-entraînement : variables de dépôt `CT_FULL=true` et `CT_RUNNER=<runner auto-hébergé avec GPU>`.

Déclencheurs :

- **Nouvelles données** : le flow `epi-ingestion` met à jour `data/raw.dvc` ; son commit sur dev lance le CT.
- **Drift** : `epi-monitoring` envoie l'événement `drift-detected` à GitHub si la variable d'environnement
  `GITHUB_CT_TOKEN` est définie sur la machine qui lance `python -m src.pipelines.serve`.
- **Manuel** : Actions → ct → Run workflow.

## Mise en place (une fois)

Dans le dépôt GitHub, **Settings** :

1. **Secrets and variables → Actions → Secrets** : `DAGSHUB_USER`, `DAGSHUB_TOKEN` (déjà présents).
2. **Secrets and variables → Actions → Variables** (facultatif) : `MLFLOW_TRACKING_URI` =
   `https://dagshub.com/ghourabianwar7/projet-epi.mlflow`, pour que les runs du CT apparaissent dans MLflow.
3. **Environments** : créer `staging`, puis `production` avec **Required reviewers** (vous deux).
   Sur un dépôt privé avec un compte gratuit, GitHub ne propose pas cette option : rendre le dépôt public,
   ou protéger la branche main (pull request obligatoire) pour garder une validation humaine.
4. **Actions → General → Workflow permissions** : cocher *Allow GitHub Actions to create and approve pull requests*
   (pull request du CT).
5. Après le premier passage du CD : profil GitHub → **Packages** → `projet-epi-api` et `projet-epi-frontend`
   → *Package settings* → visibilité publique, pour pouvoir faire `docker pull` sans se connecter.

Pour le déclenchement du CT par le drift : créer un *fine-grained personal access token* limité au dépôt
`projet-epi`, permission **Contents : Read and write**, puis, dans le terminal qui lance `serve` :

```powershell
$s = Read-Host "Token GitHub" -AsSecureString
$env:GITHUB_CT_TOKEN = [Net.NetworkCredential]::new("", $s).Password
python -m src.pipelines.serve
```

Le token reste dans ce terminal : il n'est écrit dans aucun fichier.
