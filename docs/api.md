# API de détection des EPI

API REST FastAPI qui sert le modèle YOLO11s exporté en ONNX. Documentation interactive : `/docs` (Swagger)
et `/redoc` sur chaque environnement. Spécification complète : [openapi.json](openapi.json), régénérée par
`python scripts/export_openapi.py`.

| Environnement | Adresse de l'API | Interface web |
| --- | --- | --- |
| dev (`docker compose up`) | http://localhost:8000 | http://localhost:8080 |
| staging (`deploy.py`, image `:staging`) | http://localhost:8001 | http://localhost:8091 |
| production (`deploy.py`, image `:prod`) | http://localhost:8002 | http://localhost:8082 |

## Routes

| Méthode | Route | Rôle | Réponse |
| --- | --- | --- | --- |
| GET | `/health` | état du service, version du modèle et de l'image, environnement | JSON `HealthResponse` |
| GET | `/model/metadata` | architecture, classes, seuils, métriques de test du modèle servi | JSON `ModelMetadata` |
| POST | `/predict` | détections, alertes EPI manquants, conformité | JSON `PredictionResponse` |
| POST | `/predict/visualize` | même analyse, image annotée (vert = EPI porté, rouge = manquant, bleu = autre) | `image/jpeg` |
| GET | `/metrics` | métriques Prometheus | `text/plain` |

`/predict` et `/predict/visualize` reçoivent un formulaire multipart avec un champ `file` (JPEG ou PNG, 10 Mo
maximum) et un paramètre de requête optionnel `conf` (seuil de confiance entre 0 et 1, défaut 0,25).

## Exemples

```powershell
curl.exe http://localhost:8002/health
curl.exe -F "file=@chantier.jpg" "http://localhost:8002/predict?conf=0.3"
curl.exe -F "file=@chantier.jpg" http://localhost:8002/predict/visualize -o annotee.jpg
```

Réponse de `/health` :

```json
{"status": "ok", "model_loaded": true, "model_version": "4c3b33a85bdc", "gpu_available": false,
 "execution_provider": "CPUExecutionProvider", "environment": "production", "app_version": "sha-8556b30"}
```

Réponse de `/predict` (extrait) :

```json
{
  "detections": [
    {"class_id": 0, "class_name": "helmet", "confidence": 0.91,
     "bbox": {"x1": 412.3, "y1": 88.0, "x2": 498.7, "y2": 161.2}},
    {"class_id": 6, "class_name": "no_helmet", "confidence": 0.78,
     "bbox": {"x1": 802.1, "y1": 120.4, "x2": 871.9, "y2": 190.0}}
  ],
  "alerts": [{"class_name": "no_helmet", "count": 1, "message": "1 personne sans casque"}],
  "compliant": false,
  "counts": {"helmet": 1, "no_helmet": 1},
  "image_width": 1280, "image_height": 720,
  "latency_ms": 384.2, "model_version": "4c3b33a85bdc"
}
```

`bbox` est en pixels de l'image envoyée. `compliant` vaut `false` dès qu'une classe `no_*` est détectée.
`model_version` est l'empreinte SHA-256 (12 caractères) du fichier ONNX servi ; `app_version` est le commit
de l'image Docker.

`/predict/visualize` renvoie aussi les en-têtes `X-Latency-Ms`, `X-Alerts` (nombre d'EPI manquants) et
`X-Model-Version`. Toutes les réponses portent `X-Request-Id`, qui retrouve la requête dans le journal
`predictions.jsonl`.

## Classes

| id | classe | id | classe |
| --- | --- | --- | --- |
| 0 | helmet | 6 | no_helmet |
| 1 | gloves | 7 | no_goggle |
| 2 | vest | 8 | no_gloves |
| 3 | boots | 9 | no_boots |
| 4 | goggles | 10 | forklift |
| 5 | Person | 11 | no_vest |

## Codes d'erreur

| Code | Cas |
| --- | --- |
| 400 | fichier vide, plus lourd que `MAX_UPLOAD_MB`, ou qui n'est pas une image |
| 422 | champ `file` absent, `conf` hors de [0, 1] |
| 503 | modèle non chargé (`MODEL_PATH` absent) ; `/health` répond alors `status: degraded` |

Format d'erreur : `{"detail": "Le fichier envoyé n'est pas une image valide (JPEG, PNG…)."}`

## Configuration

`configs/api.yaml`, surchargé par les variables d'environnement :

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `MODEL_PATH` | `models/best.onnx` | modèle ONNX servi |
| `CONF_THRESHOLD` | 0,25 | seuil de confiance par défaut |
| `MAX_UPLOAD_MB` | 10 | taille maximale d'une image |
| `PREDICTION_LOG` | `logs/predictions.jsonl` | journal structuré (lu par l'analyse de drift) |
| `APP_ENV` | `dev` | environnement affiché dans `/health` et utilisé par le smoke test |
| `APP_VERSION` | `local` | commit de l'image, inscrit au build par le workflow `cd` |

## Garanties testées

- `backend/tests/test_api.py` et `test_integration.py` : contrat des réponses, erreurs, en-têtes, latence p95
  sous 1 s sur 20 requêtes, environnement lu depuis les variables.
- `scripts/smoke_test.py`, après chaque déploiement : modèle chargé, bon environnement, bonne version, 12 classes,
  contrat de `/predict`, p95 sous 2 s, `/metrics` exposé.
