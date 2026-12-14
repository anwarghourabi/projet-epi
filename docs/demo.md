# Scénario de démonstration (environ 15 minutes)

Deux voix : **Ghada** (problème, données, expériences, monitoring) et **Anwar** (produit, CI/CD,
déploiement, incident). Chaque étape a une capture de secours dans les slides si le réseau ou Docker lâche.

## Préparation (la veille, puis 15 minutes avant)

```powershell
cd D:\projets\projet-epi
.\.venv\Scripts\Activate.ps1
git checkout main ; git pull
dvc pull
docker compose up -d                                              # API dev, interface, Prometheus, Grafana, Prefect
python scripts/deploy.py stop --env production                    # puis journal de prod vidé : pas de drift au départ
Remove-Item logs\production\predictions.jsonl* -ErrorAction SilentlyContinue
python scripts/deploy.py deploy --env production --tag sha-8556b30  # ou la dernière version de :prod
python scripts/deploy.py deploy --env staging    --tag sha-8556b30
python scripts/deploy.py status
```

Dans un second terminal, laissé ouvert : `python -m src.pipelines.serve` (sans `GITHUB_CT_TOKEN`, pour ne
pas lancer le CT GitHub pendant la démo).

Onglets du navigateur, dans l'ordre :

1. Interface production : http://localhost:8082
2. Swagger production : http://localhost:8002/docs
3. DagsHub, données : https://dagshub.com/ghourabianwar7/projet-epi
4. MLflow, expériences et Model Registry : https://dagshub.com/ghourabianwar7/projet-epi.mlflow
5. GitHub Actions : https://github.com/anwarghourabi/projet-epi/actions
6. Prefect : http://localhost:4200
7. Grafana (15 dernières minutes) : http://localhost:3000
8. Alertes Prometheus : http://localhost:9090/alerts

Garder deux photos de chantier sous la main : une conforme, une avec un ouvrier sans casque.

## Déroulé

| Temps | Qui | Montrer | Dire |
| --- | --- | --- | --- |
| 0:00 | Ghada | slides 1 à 3 | le problème (EPI manquants sur chantier), les 12 classes, les critères de succès |
| 1:30 | Anwar | onglet 1 : envoyer la photo sans casque | « l'alerte rouge apparaît en 0,4 s ; la version et l'environnement sont visibles » |
| 3:00 | Anwar | onglet 2 : `GET /health`, `POST /predict` | contrat JSON, `environment: production`, `app_version` = commit de l'image |
| 4:00 | Ghada | onglets 3 et 4 : DVC, runs MLflow, registry v1 / v2 / v3 | données versionnées ; Run 4 (0,629) en production, Run 5 (0,627) écarté, v3 du CT refusée |
| 6:00 | Anwar | onglet 5 : `ci-tests`, puis le graphe d'un run `cd` | lint, 4 jobs de tests, build, staging + smoke test, approbation, production |
| 7:30 | Ghada | terminal : `simulate_traffic.py --api http://localhost:8001 -n 60`, puis onglet 7 (filtre Environnement = All) | trafic normal envoyé au staging : latence, détections par classe, comparaison staging / production |
| 9:00 | Ghada | terminal : `simulate_traffic.py --api http://localhost:8002 -n 80 --darken 0.5`, puis onglet 6 : `drift-prod` → **Custom run**, `retrain_on_drift` = false | « le chantier est filmé de nuit » : drift détecté, alerte `EpiDataDrift` |
| 10:30 | Anwar | onglet 5 : le run `ct` « Refusé » | le drift déclenche ce workflow ; un modèle insuffisant ne remplace jamais la production |
| 11:30 | Anwar | terminal : `docker stop epi-prod-api-1`, onglet 8 | panne de la prod : `EpiEnvironmentDown` passe en *firing* |
| 12:30 | Anwar | terminal : `python scripts/deploy.py rollback --env production --to sha-8556b30`, puis `history` | retour en ligne vérifié par le smoke test, l'alerte s'éteint ; même chose depuis GitHub avec le workflow `rollback` |
| 14:00 | Ghada | slides de conclusion | ce que chaque phase a apporté, limites et suites |

## Si quelque chose ne marche pas

| Problème | Solution |
| --- | --- |
| Port déjà pris (8081, 8082…) | `Get-Process -Id (Get-NetTCPConnection -LocalPort 8082).OwningProcess`, puis changer `WEB_PORT` dans `deploy/prod.env` |
| L'interface ne répond pas | `python scripts/deploy.py status` ; sinon `deploy.py rollback --env production --to sha-8556b30` |
| L'alerte n'apparaît pas encore | elle attend 1 min de panne, plus 15 s de collecte : continuer à parler, revenir à l'onglet ensuite |
| `drift-prod` dit « analyse sautée » | il faut au moins 50 images dans `logs/production/predictions.jsonl` : relancer `simulate_traffic.py -n 80` |
| Pas de réseau | montrer les captures des slides |

## Remise à zéro après une répétition

```powershell
python scripts/deploy.py stop --env production
Remove-Item logs\production\predictions.jsonl*      # repartir sans drift
python scripts/deploy.py deploy --env production --tag sha-8556b30
```
