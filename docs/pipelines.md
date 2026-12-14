# Orchestration des pipelines avec Prefect

Prefect enchaîne les étapes du cycle de vie du modèle, les planifie, relance les étapes qui échouent pour
une raison passagère (réseau) et garde l'historique de chaque run avec ses logs dans une interface web.

## Architecture

```
 docker compose                             machine hôte (données, DVC, Git, MLflow)
 ┌───────────────────────────┐              ┌───────────────────────────────────────────┐
 │ prefect (serveur + UI)    │◀── API ─────▶│ python -m src.pipelines.serve             │
 │ http://localhost:4200     │   :4200/api  │   epi-ingestion   (toutes les heures)     │
 └───────────────────────────┘              │   epi-training    (dimanche 2 h)          │
 ┌───────────────────────────┐              │   epi-monitoring  (tous les jours 6 h)    │
 │                           │              │   epi-monitoring/drift-prod (6 h 30)      │
 │ pushgateway → prometheus  │◀── statut ───│   epi-training/demo-rapide (manuel)       │
 │ → grafana, alertes        │   + drift    └───────────────────────────────────────────┘
 └───────────────────────────┘
```

Le serveur Prefect ne fait que stocker les runs et afficher l'UI. Les flows s'exécutent sur la machine qui
lance `serve`, parce que c'est elle qui a les données, le cache DVC et le dépôt Git.

## Les trois flows

### `epi-ingestion` (src/pipelines/ingestion.py)

1. Liste les images déposées dans `data/incoming/images/` (labels YOLO dans `data/incoming/labels/`, même nom).
2. Valide chaque paire : image lisible et d'au moins 64 px, label présent, 5 valeurs par ligne,
   classe entre 0 et 11, coordonnées dans [0, 1].
3. Paires valides : déplacées dans `data/raw/.../images/train` avec un préfixe `new_<date>_`.
   Paires invalides : déplacées dans `data/incoming/rejected/` avec un fichier `.reason.txt`.
4. `dvc add data/raw` (et `dvc push` si `dvc_push: true`), tâche relancée 2 fois en cas d'erreur.
5. Écrit `reports/ingestion.json` et incrémente le compteur d'images en attente d'entraînement.

### `epi-training` (src/pipelines/training.py)

1. Lance `epi-ingestion` en sous-flow.
2. Moins de 20 nouvelles images depuis le dernier entraînement : s'arrête (sauf `force=True`).
3. Note la version MLflow qui porte l'alias `production` et les métriques du dernier commit.
4. `dvc pull` (relancé 2 fois), puis `dvc repro` (relancé 1 fois, arrêté après 12 h).
5. Décision : le candidat doit respecter `configs/success_criteria.yaml` **et** battre le modèle en
   production sur `test_mAP50_95`.
6. Accepté : le nouveau `models/best.onnx` reste en place ; il reste à committer `dvc.lock` et `reports/`,
   puis `dvc push`. Refusé, ou `dvc repro` en échec : `params.yaml`, `dvc.lock`, `reports/` et `models/`
   reviennent à l'état du dernier commit et l'alias MLflow `production` est remis sur l'ancienne version.
   Ces fichiers doivent donc être committés avant de lancer le flow.

Paramètres : `quick` (entraînement de démo), `force`, `ingest`, `pull`.

### `epi-monitoring` (src/pipelines/monitoring.py)

1. `src/monitoring/drift.py` sur les 500 dernières prédictions de `logs/predictions.jsonl`
   (rapport HTML, `reports/drift.json`, scores envoyés à la Pushgateway ; relancé 2 fois).
2. Drift confirmé et `retrain_on_drift: true` : lance `epi-training` avec `force=True`.

Le paramètre `log` choisit le journal analysé. Le déploiement `drift-prod` l'utilise pour surveiller l'API
de production : `logs/production/predictions.jsonl` (`monitoring.log_production` dans `configs/pipeline.yaml`).

## Gestion des erreurs

| Mécanisme | Où |
| --- | --- |
| Relance automatique (`retries`, `retry_delay_seconds`) | `dvc pull`, `dvc push`/`add`, `dvc repro`, analyse de drift |
| Délai maximal | `dvc repro` arrêté après `repro_timeout_h` |
| Retour arrière | `epi-training` restaure le dernier état validé si le candidat est refusé ou si `dvc repro` plante |
| Mise en quarantaine | images ou labels invalides dans `data/incoming/rejected/` avec la raison |
| Statut vers Prometheus | hooks `on_completion`, `on_failure`, `on_crashed` : métrique `epi_pipeline_last_status{flow}` |
| Alertes | `EpiPipelineFailed` (un flow a échoué), `EpiDriftCheckStale` (pas d'analyse de drift depuis 2 jours) |

Les sorties des commandes (`dvc`, `git`) sont recopiées dans les logs du run, visibles dans l'UI.

## Lancer

```powershell
pip install prefect==3.9.5                                       # dans le .venv
prefect config set PREFECT_API_URL=http://localhost:4200/api    # une seule fois
docker compose up -d prefect pushgateway prometheus grafana
python -m src.pipelines.serve                                   # laisser ce terminal ouvert
```

Sans `serve`, chaque flow se lance aussi directement (le run apparaît quand même dans l'UI) :

```powershell
python -m src.pipelines.ingestion
python -m src.pipelines.training --quick --force
python -m src.pipelines.monitoring --no-retrain
```

Plannings, seuils et mode démo : `configs/pipeline.yaml`.

## Scénario de démonstration

1. Ouvrir http://localhost:4200 : onglet **Deployments**, les 5 déploiements et leurs plannings.
2. Copier quelques images de `data/processed/images/test` (et leurs labels) dans `data/incoming/`, dont une
   avec un label invalide. Lancer `epi-ingestion/ingestion-horaire` (**Run → Quick run**) : les images valides
   rejoignent `data/raw`, l'invalide part dans `rejected/`.
3. `python scripts/simulate_traffic.py -n 100 --darken 0.5` puis lancer `epi-monitoring/drift-quotidien` :
   drift détecté, panneau rouge dans Grafana, puis `epi-training` démarre en sous-flow
   (pour la démo, mettre `quick: true` dans les paramètres du run).
4. Ou lancer `epi-training/demo-rapide` : une époque sur 5 % des images, modèle refusé par les critères de
   succès, retour automatique au modèle en production. Le graphe du run montre chaque tâche.
5. Grafana, panneau *Pipelines Prefect* : statut OK / ÉCHEC du dernier run de chaque flow.

Après la démo d'ingestion, revenir au dataset d'origine :
`git checkout -- data/raw.dvc`, `dvc checkout --force data/raw`, puis supprimer `data/incoming/`.
