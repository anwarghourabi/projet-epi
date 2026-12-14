"""Consulte et pilote le Model Registry MLflow (modèle « epi-detector ») : lister, promouvoir, revenir en arrière.

    python scripts/model_registry.py list
    python scripts/model_registry.py promote  --version 3            # alias production -> v3
    python scripts/model_registry.py rollback                        # production -> version précédente
    python scripts/model_registry.py rollback --to 1

Le registre utilisé est celui de MLFLOW_TRACKING_URI (DagsHub par exemple), sinon mlflow.db à la racine.
Chaque changement d'alias est tracé dans les tags de la version (promoted_at, promoted_from).

L'alias « production » est l'enregistrement officiel du modèle en service. Le fichier servi, lui, est
models/best.onnx, embarqué dans l'image Docker : revenir en arrière sur le service se fait en redéployant
l'image qui contenait l'ancien modèle (python scripts/deploy.py rollback). Les deux vont ensemble.
"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTERED_NAME = "epi-detector"
ALIAS = "production"


def client():
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    from mlflow import MlflowClient
    return MlflowClient()


def versions(c) -> list:
    return sorted(c.search_model_versions(f"name='{REGISTERED_NAME}'"), key=lambda v: int(v.version))


def current_production(c) -> str | None:
    try:
        return str(c.get_model_version_by_alias(REGISTERED_NAME, ALIAS).version)
    except Exception:
        return None


def previous_version(all_versions: list[str], current: str | None) -> str | None:
    """Version la plus récente plus ancienne que celle en production."""
    older = [int(v) for v in all_versions if current is None or int(v) < int(current)]
    return str(max(older)) if older else None


def show(c) -> int:
    items = versions(c)
    if not items:
        print(f"Aucune version de {REGISTERED_NAME} dans {os.environ['MLFLOW_TRACKING_URI']}")
        return 1
    aliases = {}
    for alias, version in c.get_registered_model(REGISTERED_NAME).aliases.items():
        aliases.setdefault(str(version), []).append(alias)
    print(f"{REGISTERED_NAME} ({os.environ['MLFLOW_TRACKING_URI']})")
    print(f"{'version':<8} {'créée le':<17} {'mAP50-95 test':<14} {'run':<10} alias")
    for v in items:
        created = datetime.fromtimestamp(v.creation_timestamp / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")
        score = v.tags.get("test_mAP50_95", "-")
        print(f"{v.version!s:<8} {created:<17} {score:<14} {(v.run_id or '-')[:8]:<10} "
              f"{', '.join(aliases.get(str(v.version), []))}")
    return 0


def set_production(c, version: str) -> int:
    known = [str(v.version) for v in versions(c)]
    if version not in known:
        print(f"La version {version} n'existe pas (versions : {', '.join(known) or 'aucune'}).")
        return 1
    current = current_production(c)
    if current == version:
        print(f"La version {version} est déjà en production.")
        return 0
    c.set_registered_model_alias(REGISTERED_NAME, ALIAS, version)
    c.set_model_version_tag(REGISTERED_NAME, version, "promoted_at", datetime.now(timezone.utc).isoformat())
    c.set_model_version_tag(REGISTERED_NAME, version, "promoted_from", current or "aucune")
    print(f"Alias '{ALIAS}' : version {current or 'aucune'} -> {version}.")
    print("Pense à redéployer l'image qui contient ce modèle : python scripts/deploy.py rollback --env production")
    return 0


def rollback(c, to: str | None) -> int:
    current = current_production(c)
    target = to or previous_version([str(v.version) for v in versions(c)], current)
    if not target:
        print(f"Pas de version plus ancienne que la {current} : rien à restaurer.")
        return 1
    return set_production(c, target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="versions, scores et alias")
    p = sub.add_parser("promote", help="mettre une version en production")
    p.add_argument("--version", required=True)
    p = sub.add_parser("rollback", help="remettre la version précédente en production")
    p.add_argument("--to", help="version cible (défaut : celle d'avant)")
    args = parser.parse_args()

    c = client()
    if args.command == "list":
        return show(c)
    if args.command == "promote":
        return set_production(c, args.version)
    return rollback(c, args.to)


if __name__ == "__main__":
    sys.exit(main())
