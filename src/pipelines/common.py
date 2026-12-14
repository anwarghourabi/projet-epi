"""Outils partagés par les flows : configuration, commandes externes, statut poussé vers Prometheus."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml
from prefect import get_run_logger

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "pipeline.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["pushgateway"] = os.getenv("PUSHGATEWAY", cfg.get("pushgateway") or "")
    return cfg


def resolve(path: str | Path) -> Path:
    """Chemin relatif au dépôt (les flows peuvent être lancés depuis n'importe quel dossier)."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


STATE_PATH = ROOT / "data" / "incoming" / "state.json"


def pending_images() -> int:
    """Images ingérées depuis le dernier entraînement (compteur partagé entre les flows)."""
    try:
        return int(json.loads(STATE_PATH.read_text())["new_images_since_training"])
    except (OSError, ValueError, KeyError):
        return 0


def add_pending_images(n: int) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps({"new_images_since_training": pending_images() + n if n else 0}))


class CommandError(RuntimeError):
    pass


def run_cmd(args: list[str], timeout: float | None = None) -> str:
    """Lance une commande depuis la racine du dépôt, recopie sa sortie dans les logs Prefect
    et lève CommandError si elle échoue (Prefect peut alors relancer la tâche)."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(args))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    lines, start = [], time.monotonic()
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            lines.append(line)
            logger.info(line[-500:])
        if timeout and time.monotonic() - start > timeout:
            proc.kill()
            raise CommandError(f"{args[0]} arrêté après {timeout:.0f} s")
    code = proc.wait()
    if code != 0:
        tail = "\n".join(lines[-15:])
        raise CommandError(f"`{' '.join(args)}` a échoué (code {code}) :\n{tail}")
    return "\n".join(lines)


def dvc(*args: str, timeout: float | None = None) -> str:
    """dvc lancé avec le Python courant : marche aussi sous Windows sans dvc dans le PATH."""
    return run_cmd([sys.executable, "-m", "dvc", *args], timeout=timeout)


def push_status(flow: str, ok: bool, gateway: str, **values: float) -> None:
    """Publie l'état du dernier run sur la Pushgateway (alerte EpiPipelineFailed dans Prometheus).
    Ne fait jamais échouer le flow : la Pushgateway peut être arrêtée."""
    if not gateway:
        return
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    registry = CollectorRegistry()
    Gauge("epi_pipeline_last_status", "1 si le dernier run a réussi, 0 sinon", registry=registry).set(int(ok))
    Gauge("epi_pipeline_last_run_timestamp_seconds", "fin du dernier run", registry=registry).set_to_current_time()
    for name, value in values.items():
        Gauge(f"epi_pipeline_{name}", name, registry=registry).set(value)
    try:
        push_to_gateway(gateway, job="epi-pipelines", grouping_key={"flow": flow}, registry=registry)
    except OSError as err:
        try:
            get_run_logger().warning("Pushgateway %s injoignable : %s", gateway, err)
        except Exception:
            print(f"Pushgateway {gateway} injoignable : {err}")


def status_hooks(flow_name: str):
    """Hooks Prefect on_completion / on_failure qui publient le statut du flow."""
    def on_completion(flow, flow_run, state):
        push_status(flow_name, True, load_config()["pushgateway"])

    def on_failure(flow, flow_run, state):
        push_status(flow_name, False, load_config()["pushgateway"])

    return {"on_completion": [on_completion], "on_failure": [on_failure], "on_crashed": [on_failure]}
