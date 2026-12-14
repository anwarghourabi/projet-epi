"""Déploie, vérifie et ramène en arrière staging ou production, à partir des images publiées sur GHCR.

    python scripts/deploy.py status                                   # ce qui tourne dans chaque environnement
    python scripts/deploy.py versions                                 # versions disponibles sur le registry
    python scripts/deploy.py deploy   --env production --tag sha-2a889bf
    python scripts/deploy.py rollback --env production                # version précédente du journal
    python scripts/deploy.py rollback --env production --to sha-931e053
    python scripts/deploy.py history  --env production
    python scripts/deploy.py stop     --env staging

Un déploiement = docker compose pull + up --wait (deploy/docker-compose.yml), puis scripts/smoke_test.py.
Si le smoke test échoue, la version qui tournait avant est relancée (rollback automatique) : l'environnement
n'est jamais laissé avec une version cassée. Chaque action est écrite dans logs/deployments/<env>.jsonl
et poussée vers la Pushgateway (variable PUSHGATEWAY, défaut localhost:9091 ; vide = désactivé), d'où
Grafana affiche la version déployée et l'historique des rollbacks.
Seule la bibliothèque standard est utilisée (le smoke test, lui, a besoin de httpx et pillow).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
HISTORY_DIR = ROOT / "logs" / "deployments"
ENVS = {
    "staging": {"env_file": DEPLOY / "staging.env", "project": "epi-staging"},
    "production": {"env_file": DEPLOY / "prod.env", "project": "epi-prod"},
}
DEFAULT_REGISTRY = "ghcr.io/anwarghourabi"
MUTABLE_TAGS = ("staging", "prod", "latest")


class DeployError(RuntimeError):
    pass


# ---------------------------------------------------------------- configuration

def read_env_file(path: Path) -> dict:
    """Lit un fichier KEY=VALUE (lignes vides et commentaires ignorés)."""
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def env_config(env: str) -> dict:
    cfg = read_env_file(ENVS[env]["env_file"])
    cfg.setdefault("REGISTRY", os.environ.get("REGISTRY", DEFAULT_REGISTRY))
    return cfg


def api_url(env: str) -> str:
    return f"http://localhost:{env_config(env)['API_PORT']}"


# ---------------------------------------------------------------- état et journal

def live_version(env: str, timeout: float = 3) -> dict | None:
    """Version qui répond sur /health (None si l'environnement est arrêté)."""
    try:
        with urllib.request.urlopen(f"{api_url(env)}/health", timeout=timeout) as resp:
            health = json.load(resp)
    except (OSError, ValueError):
        return None
    return {"app_version": health.get("app_version"), "model_version": health.get("model_version"),
            "environment": health.get("environment"), "model_loaded": health.get("model_loaded")}


def history_path(env: str) -> Path:
    return HISTORY_DIR / f"{env}.jsonl"


def read_history(env: str) -> list[dict]:
    path = history_path(env)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def record(env: str, entry: dict) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "env": env, **entry}
    with history_path(env).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def rollback_target(history: list[dict], current: str | None) -> str | None:
    """Dernière version déployée avec succès, différente de celle qui tourne maintenant."""
    for entry in reversed(history):
        version = entry.get("version")
        if entry.get("success") and version and version != current and version.startswith("sha-"):
            return version
    return None


def metrics_payload(version: str, requested: str, action: str, success: bool, now: float) -> str:
    """Métriques au format texte Prometheus, poussées dans le groupe epi-deployments/<env>."""
    return (
        "# HELP epi_deployment_info Version servie par l'environnement (valeur toujours 1)\n"
        "# TYPE epi_deployment_info gauge\n"
        f'epi_deployment_info{{version="{version}",requested="{requested}",action="{action}"}} 1\n'
        "# HELP epi_deployment_success 1 si la version demandée tourne, 0 si elle a été annulée\n"
        "# TYPE epi_deployment_success gauge\n"
        f"epi_deployment_success {int(success)}\n"
        "# HELP epi_deployment_timestamp_seconds Heure du dernier déploiement ou rollback\n"
        "# TYPE epi_deployment_timestamp_seconds gauge\n"
        f"epi_deployment_timestamp_seconds {now:.0f}\n"
    )


def pushgateway_url(env: str) -> str | None:
    gateway = os.environ.get("PUSHGATEWAY", "localhost:9091")
    if not gateway:
        return None
    if not gateway.startswith("http"):
        gateway = "http://" + gateway
    return f"{gateway.rstrip('/')}/metrics/job/epi-deployments/env/{env}"


def push_metrics(env: str, body: str | None) -> None:
    """body=None supprime le groupe (environnement arrêté). Un échec n'interrompt jamais le déploiement."""
    url = pushgateway_url(env)
    if not url:
        return
    data = body.encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="PUT" if body is not None else "DELETE")
    try:
        urllib.request.urlopen(req, timeout=5).close()
    except OSError as err:
        print(f"(Pushgateway injoignable, métriques non envoyées : {err})")


# ---------------------------------------------------------------- docker compose et smoke test

def compose(env: str, tag: str, *args: str) -> None:
    cfg = env_config(env)
    (ROOT / "logs" / cfg["APP_ENV"]).mkdir(parents=True, exist_ok=True)   # volume du journal de prédictions
    cmd = ["docker", "compose", "-f", str(DEPLOY / "docker-compose.yml"), "--env-file", str(ENVS[env]["env_file"]),
           "-p", ENVS[env]["project"], *args]
    print("$", " ".join(cmd[2:]), f"(IMAGE_TAG={tag})")
    result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "IMAGE_TAG": tag})
    if result.returncode != 0:
        raise DeployError(f"docker compose {args[0]} a échoué (code {result.returncode})")


def smoke_test(env: str, tag: str) -> bool:
    cmd = [sys.executable, str(ROOT / "scripts" / "smoke_test.py"), "--api", api_url(env), "--env", env]
    if tag.startswith("sha-"):
        cmd += ["--version", tag]   # les tags staging/prod/latest bougent : on ne vérifie que les sha
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def start(env: str, tag: str) -> bool:
    """Lance la version et la vérifie. False si docker compose ou le smoke test échoue."""
    try:
        compose(env, tag, "pull")
        compose(env, tag, "up", "-d", "--wait", "--wait-timeout", "180")
    except DeployError as err:
        print(f"ÉCHEC  {err}")
        return False
    return smoke_test(env, tag)


# ---------------------------------------------------------------- commandes

def deploy(env: str, tag: str, action: str = "deploy") -> int:
    before = live_version(env)
    previous = before["app_version"] if before else None
    print(f"\n== {action} {env} : {previous or 'rien'} -> {tag}")
    started = time.monotonic()

    if start(env, tag):
        version = (live_version(env) or {}).get("app_version") or tag
        record(env, {"action": action, "requested": tag, "version": version, "previous": previous, "success": True,
                     "duration_s": round(time.monotonic() - started)})
        push_metrics(env, metrics_payload(version, tag, action, True, time.time()))
        print(f"\n{env} : {version} déployé et vérifié ({api_url(env)}).")
        return 0

    record(env, {"action": action, "requested": tag, "version": None, "previous": previous, "success": False,
                 "duration_s": round(time.monotonic() - started)})
    if previous and previous.startswith("sha-") and previous != tag:
        print(f"\n== rollback automatique {env} -> {previous}")
        restored = start(env, previous)
        record(env, {"action": "auto-rollback", "requested": previous, "version": previous if restored else None,
                     "previous": tag, "success": restored})
        push_metrics(env, metrics_payload(previous if restored else "aucune", tag, "auto-rollback", False,
                                          time.time()))
        print(f"\n{env} : {tag} refusé ; {previous} {'restauré' if restored else 'NON restauré, intervenir'}.")
    else:
        push_metrics(env, metrics_payload("aucune", tag, action, False, time.time()))
        print(f"\n{env} : {tag} refusé, et aucune version précédente connue à relancer.")
    return 1


def rollback(env: str, to: str | None) -> int:
    current = (live_version(env) or {}).get("app_version")
    target = to or rollback_target(read_history(env), current)
    if not target:
        print("Aucune version précédente dans le journal. Choisis-en une avec :\n"
              "  python scripts/deploy.py versions\n"
              f"  python scripts/deploy.py rollback --env {env} --to sha-xxxxxxx")
        return 1
    if target == current:
        print(f"{env} tourne déjà en {current}.")
        return 0
    return deploy(env, target, action="rollback")


def status() -> int:
    for env in ENVS:
        live = live_version(env)
        if live:
            print(f"{env:<11} {api_url(env):<24} image {live['app_version']:<12} modèle {live['model_version']}"
                  f"{'' if live['model_loaded'] else '  (MODÈLE NON CHARGÉ)'}")
        else:
            print(f"{env:<11} {api_url(env):<24} arrêté")
    return 0


def history(env: str) -> int:
    entries = read_history(env)
    if not entries:
        print(f"Aucun déploiement enregistré pour {env} ({history_path(env)}).")
    for e in entries:
        result = "OK   " if e.get("success") else "ÉCHEC"
        print(f"{e['timestamp']}  {e['action']:<13} {result}  demandé {e.get('requested')!s:<12} "
              f"en service {e.get('version')!s:<12} avant {e.get('previous')}")
    return 0


def stop(env: str) -> int:
    compose(env, env_config(env).get("IMAGE_TAG", env), "down")
    record(env, {"action": "stop", "requested": None, "version": None, "previous": None, "success": True})
    push_metrics(env, None)
    return 0


def registry_tags(registry: str = DEFAULT_REGISTRY, image: str = "projet-epi-api") -> dict[str, str]:
    """Tags de l'image sur GHCR et leur digest (lecture anonyme : les packages sont publics)."""
    host, owner = registry.split("/", 1)
    repo = f"{owner}/{image}"
    with urllib.request.urlopen(f"https://{host}/token?scope=repository:{repo}:pull", timeout=10) as resp:
        token = json.load(resp)["token"]
    headers = {"Authorization": f"Bearer {token}"}
    req = urllib.request.Request(f"https://{host}/v2/{repo}/tags/list", headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        tags = json.load(resp)["tags"]
    accept = ", ".join(["application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json",
                        "application/vnd.docker.distribution.manifest.list.v2+json",
                        "application/vnd.docker.distribution.manifest.v2+json"])
    digests = {}
    for tag in tags:
        req = urllib.request.Request(f"https://{host}/v2/{repo}/manifests/{tag}", method="HEAD",
                                     headers={**headers, "Accept": accept})
        with urllib.request.urlopen(req, timeout=10) as resp:
            digests[tag] = resp.headers.get("Docker-Content-Digest", "")
    return digests


def versions() -> int:
    registry = os.environ.get("REGISTRY", DEFAULT_REGISTRY)
    try:
        digests = registry_tags(registry)
    except (OSError, ValueError, KeyError) as err:
        print(f"Registry {registry} illisible : {err}")
        return 1
    aliases = {}
    for alias in MUTABLE_TAGS:
        for tag, digest in digests.items():
            if tag.startswith("sha-") and digest and digest == digests.get(alias):
                aliases.setdefault(tag, []).append(alias)
    print(f"Images {registry}/projet-epi-api :")
    for tag in sorted(t for t in digests if t.startswith("sha-")):
        print(f"  {tag:<12} {digests[tag][:19]}  {', '.join(aliases.get(tag, []))}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="version servie par chaque environnement")
    sub.add_parser("versions", help="versions disponibles sur le registry GHCR")
    p = sub.add_parser("deploy", help="déployer une version puis la vérifier")
    p.add_argument("--env", choices=ENVS, required=True)
    p.add_argument("--tag", required=True, help="sha-xxxxxxx (recommandé), staging ou prod")
    p = sub.add_parser("rollback", help="revenir à la version précédente (ou à --to)")
    p.add_argument("--env", choices=ENVS, required=True)
    p.add_argument("--to", help="version cible, ex. sha-931e053 (défaut : la précédente du journal)")
    for name in ("history", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--env", choices=ENVS, required=True)
    args = parser.parse_args()

    if args.command == "deploy":
        return deploy(args.env, args.tag)
    if args.command == "rollback":
        return rollback(args.env, args.to)
    if args.command in ("history", "stop"):
        return globals()[args.command](args.env)
    return globals()[args.command]()


if __name__ == "__main__":
    sys.exit(main())
