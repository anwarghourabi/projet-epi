#!/bin/sh
# Prépare DVC et MLflow puis lance la commande demandée (par défaut : dvc repro).
set -e

# DVC a besoin d'un dépôt Git ; dans l'image, .git n'est pas copié
if [ ! -d .git ]; then
  git init -q && git add -A >/dev/null 2>&1 && git -c user.email=ci@local -c user.name=ci commit -qm "image" || true
fi

if [ -n "$DAGSHUB_USER" ] && [ -n "$DAGSHUB_TOKEN" ]; then
  dvc remote modify --local origin auth basic
  dvc remote modify --local origin user "$DAGSHUB_USER"
  dvc remote modify --local origin password "$DAGSHUB_TOKEN"
  export MLFLOW_TRACKING_USERNAME="$DAGSHUB_USER" MLFLOW_TRACKING_PASSWORD="$DAGSHUB_TOKEN"
else
  echo "DAGSHUB_USER / DAGSHUB_TOKEN absents : dvc pull et MLflow distant ne marcheront pas." >&2
fi

# Essai rapide : surcharge de params.yaml par variables d'environnement
python - <<'PY'
import os, yaml
p = yaml.safe_load(open("params.yaml"))
for key, cast in (("EPOCHS", int), ("FRACTION", float), ("BATCH", int)):
    if os.getenv(key):
        p["train"][key.lower()] = cast(os.environ[key])
        print(f"params.yaml : train.{key.lower()} = {os.environ[key]}")
yaml.safe_dump(p, open("params.yaml", "w"), sort_keys=False)
PY

dvc pull -q || echo "dvc pull incomplet : les étapes manquantes seront recalculées" >&2
exec "$@"
