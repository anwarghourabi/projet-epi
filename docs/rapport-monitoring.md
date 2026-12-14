# Rapport de monitoring

Ce rapport résume ce que le système surveille, les seuils retenus, et ce qui a été observé pendant les tests
de décembre 2026 (scénarios de panne et de drift provoqués volontairement). Détail technique :
[monitoring.md](monitoring.md) et [deploiement.md](deploiement.md).

## 1. Ce qui est surveillé

| Niveau | Question | Mesure | Outil |
| --- | --- | --- | --- |
| Service | L'API répond-elle ? | `up`, `epi_model_loaded` | Prometheus |
| Service | Est-elle assez rapide ? | latence d'inférence p50 / p95 | Prometheus, Grafana |
| Service | Renvoie-t-elle des erreurs ? | part des réponses non 200 | Prometheus |
| Données | Les images reçues ressemblent-elles à celles d'entraînement ? | luminosité, contraste, netteté (Wasserstein normalisé) | Evidently |
| Modèle | Le modèle est-il aussi sûr de lui qu'avant ? | confiance moyenne, répartition des classes prédites (Jensen-Shannon) | Prometheus, Evidently |
| Métier | Y a-t-il beaucoup d'EPI manquants ? | `epi_missing_ppe_total` par classe | Grafana |
| Pipelines | Les flows tournent-ils ? | statut et date du dernier run | Pushgateway |
| Déploiement | Quelle version tourne, a-t-elle été annulée ? | `epi_deployment_info`, `epi_deployment_success` | Pushgateway |

Les trois environnements (dev, staging, production) sont distingués par le label `env`.

## 2. Seuils et alertes

| Alerte | Seuil | Pourquoi ce seuil |
| --- | --- | --- |
| `EpiApiDown` / `EpiEnvironmentDown` | pas de réponse pendant 1 min | une coupure courte (redémarrage) ne doit pas réveiller |
| `EpiModelNotLoaded` | modèle absent 1 min | l'API répond 503 : service inutilisable |
| `EpiHighLatency` | p95 > 1 s pendant 5 min | critère de succès : inférence CPU ≤ 1 000 ms |
| `EpiHighErrorRate` | > 5 % d'erreurs pendant 5 min | au-delà, problème de client ou de modèle |
| `EpiDataDrift` | au moins 2 des 4 mesures au-dessus du seuil (0,3 ; 0,1 pour les classes), 50 images minimum | calibré par simulation : 0 fausse alerte sur 30 essais sans drift |
| `EpiLowConfidence` | confiance moyenne < 0,5 pendant 15 min | signe de dégradation sans attendre l'analyse de drift |
| `EpiPipelineFailed` | dernier run d'un flow en échec | le ré-entraînement automatique ne doit pas s'arrêter en silence |
| `EpiDriftCheckStale` | pas d'analyse de drift depuis 2 jours | la surveillance elle-même est surveillée |
| `EpiDeploymentRolledBack` | smoke test échoué, version annulée | une mise en production a raté et doit être examinée |
| `EpiStagingProdMismatch` | versions différentes depuis 24 h (info) | une version validée attend sa promotion |
| `EpiManyMissingPPE` | > 20 EPI manquants en 10 min (info) | indicateur métier pour le responsable sécurité |

## 3. Ce qui a été observé

| Test | Ce qu'on a fait | Résultat observé |
| --- | --- | --- |
| Performance en production | `smoke_test.py` après chaque déploiement de `sha-2a889bf` et `sha-931e053` | latence p95 entre 245 et 460 ms sur CPU, sous le seuil de 1 s ; modèle `4c3b33a85bdc` chargé à chaque fois |
| Drift provoqué | `simulate_traffic.py --darken 0.5` (chantier filmé « de nuit »), puis flow `drift-quotidien` | drift détecté, alerte `EpiDataDrift`, ré-entraînement demandé |
| Image invalide | ingestion d'une image annotée avec une classe 42 | refusée par `epi-ingestion` (« classe 42 inconnue »), 3 autres acceptées |
| Ré-entraînement de mauvaise qualité | workflow `ct` en mode rapide (1 époque, 5 % des images) | mAP50-95 0,005 < 0,6 : modèle refusé, version 3 du registry en `staging` seulement, production inchangée (v1, 0,629) |
| Panne de la production | `docker stop epi-prod-api-1` | `EpiEnvironmentDown` en *firing* après 1 à 2 min ; `deploy.py rollback` remet le service, l'alerte s'éteint |
| Déploiement d'une version cassée | image sans modèle déployée par `deploy.py` (test sur une copie du projet) | smoke test en échec, version précédente relancée automatiquement en 35 s, `EpiDeploymentRolledBack` |
| Rollback | `deploy.py rollback` en production, workflow `rollback` sur staging | retour sur `sha-931e053` vérifié par le smoke test dans les deux cas |

## 4. Lecture du tableau de bord

- **Rangée du haut** : modèle chargé, volume, taux d'erreur, latence p95, images non conformes, drift.
  Le filtre **Environnement** permet de ne regarder que la production.
- **Milieu** : trafic par statut HTTP, latences p50/p95, EPI manquants et détections par classe, confiance,
  luminosité, scores de drift.
- **Bas** : alertes actives, état des pipelines Prefect, puis la ligne **Déploiements** (API en ligne,
  version servie, dernière action, trafic et latence par environnement).

## 5. Limites et améliorations possibles

- **Pas de vérité terrain en production** : sans annotations des images reçues, on ne mesure pas la
  précision réelle ; on la suit indirectement (confiance, répartition des classes, drift). Une boucle
  d'annotation d'un échantillon (ex. 50 images par semaine) donnerait une mesure directe.
- **Drift sur des caractéristiques simples** : luminosité, contraste et netteté captent les changements de
  conditions de prise de vue, pas un nouveau type d'EPI. Un drift sur des embeddings d'images serait plus fin.
- **Alertes visibles mais non envoyées** : les alertes s'affichent dans Prometheus et Grafana ; un
  Alertmanager vers un e-mail ou Slack serait l'étape suivante.
- **Une seule machine** : staging et production tournent sur le même poste. Sur un vrai serveur, seule
  l'adresse des cibles Prometheus et la commande de déploiement changent.
