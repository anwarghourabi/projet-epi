"""Tests de scripts/deploy.py (déploiement et rollback) et scripts/model_registry.py (alias MLflow).

Docker n'est pas lancé : on remplace start() (compose + smoke test) et live_version() (/health).
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deploy = load("deploy")


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    """Environnement simulé : une version « en service », un journal et une Pushgateway isolés."""
    state = {"live": None, "broken": set(), "started": [], "pushed": []}
    monkeypatch.setattr(deploy, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(deploy, "live_version", lambda env, timeout=3: (
        {"app_version": state["live"], "model_version": "abc", "environment": env, "model_loaded": True}
        if state["live"] else None))

    def start(env, tag):
        state["started"].append(tag)
        if tag in state["broken"]:
            state["live"] = None
            return False
        state["live"] = tag
        return True

    monkeypatch.setattr(deploy, "start", start)
    monkeypatch.setattr(deploy, "push_metrics", lambda env, body: state["pushed"].append(body))
    return state


def test_env_files_are_consistent():
    for env, spec in deploy.ENVS.items():
        cfg = deploy.read_env_file(spec["env_file"])
        assert cfg["APP_ENV"] == env
        assert cfg["API_PORT"].isdigit() and cfg["WEB_PORT"].isdigit()
    ports = [deploy.read_env_file(s["env_file"])[k] for s in deploy.ENVS.values() for k in ("API_PORT", "WEB_PORT")]
    assert len(set(ports)) == len(ports) and "8000" not in ports and "8080" not in ports   # pas de conflit avec dev


def test_read_env_file_ignores_comments(tmp_path):
    f = tmp_path / "x.env"
    f.write_text("# commentaire\n\nA=1\nB = deux \n# C=3\n", encoding="utf-8")
    assert deploy.read_env_file(f) == {"A": "1", "B": "deux"}


def test_rollback_target_skips_current_failed_and_mutable():
    history = [
        {"version": "sha-aaaaaaa", "success": True},
        {"version": "sha-bbbbbbb", "success": True},
        {"version": None, "success": False},
        {"version": "prod", "success": True},
        {"version": "sha-ccccccc", "success": True},
    ]
    assert deploy.rollback_target(history, current="sha-ccccccc") == "sha-bbbbbbb"
    assert deploy.rollback_target(history, current="sha-zzzzzzz") == "sha-ccccccc"
    assert deploy.rollback_target([], current=None) is None


def test_metrics_payload_format():
    body = deploy.metrics_payload("sha-aaaaaaa", "sha-bbbbbbb", "auto-rollback", False, 1700000000.4)
    assert 'epi_deployment_info{version="sha-aaaaaaa",requested="sha-bbbbbbb",action="auto-rollback"} 1' in body
    assert "epi_deployment_success 0" in body and "epi_deployment_timestamp_seconds 1700000000" in body


@pytest.mark.parametrize("value,expected", [
    ("localhost:9091", "http://localhost:9091/metrics/job/epi-deployments/env/production"),
    ("http://pg:9091/", "http://pg:9091/metrics/job/epi-deployments/env/production"),
    ("", None),
])
def test_pushgateway_url(monkeypatch, value, expected):
    monkeypatch.setenv("PUSHGATEWAY", value)
    assert deploy.pushgateway_url("production") == expected


def test_deploy_records_success(fake_env):
    assert deploy.deploy("production", "sha-aaaaaaa") == 0
    assert deploy.deploy("production", "sha-bbbbbbb") == 0
    history = deploy.read_history("production")
    assert [(h["version"], h["previous"], h["success"]) for h in history] == [
        ("sha-aaaaaaa", None, True), ("sha-bbbbbbb", "sha-aaaaaaa", True)]
    assert "epi_deployment_success 1" in fake_env["pushed"][-1]


def test_failed_deploy_restores_previous_version(fake_env):
    deploy.deploy("production", "sha-aaaaaaa")
    fake_env["broken"].add("sha-badbad0")
    assert deploy.deploy("production", "sha-badbad0") == 1
    assert fake_env["live"] == "sha-aaaaaaa"                      # rollback automatique
    assert fake_env["started"] == ["sha-aaaaaaa", "sha-badbad0", "sha-aaaaaaa"]
    actions = [(h["action"], h["success"]) for h in deploy.read_history("production")]
    assert actions[-2:] == [("deploy", False), ("auto-rollback", True)]
    assert "epi_deployment_success 0" in fake_env["pushed"][-1]


def test_failed_first_deploy_has_nothing_to_restore(fake_env):
    fake_env["broken"].add("sha-badbad0")
    assert deploy.deploy("staging", "sha-badbad0") == 1
    assert fake_env["started"] == ["sha-badbad0"]


def test_rollback_goes_to_previous_successful_version(fake_env):
    for tag in ("sha-aaaaaaa", "sha-bbbbbbb"):
        deploy.deploy("production", tag)
    fake_env["broken"].add("sha-badbad0")
    deploy.deploy("production", "sha-badbad0")                    # échoue, sha-bbbbbbb relancé
    assert deploy.rollback("production", None) == 0
    assert fake_env["live"] == "sha-aaaaaaa"
    assert deploy.read_history("production")[-1]["action"] == "rollback"


def test_rollback_explicit_target_and_noop(fake_env):
    deploy.deploy("production", "sha-aaaaaaa")
    assert deploy.rollback("production", "sha-aaaaaaa") == 0       # déjà en service : rien à faire
    assert fake_env["started"] == ["sha-aaaaaaa"]
    assert deploy.rollback("production", "sha-ccccccc") == 0
    assert fake_env["live"] == "sha-ccccccc"


def test_rollback_without_history_asks_for_a_version(fake_env, capsys):
    assert deploy.rollback("production", None) == 1
    assert "--to sha-" in capsys.readouterr().out


def test_history_is_jsonl(fake_env):
    deploy.deploy("staging", "sha-aaaaaaa")
    line = (deploy.HISTORY_DIR / "staging.jsonl").read_text(encoding="utf-8").strip()
    entry = json.loads(line)
    assert entry["env"] == "staging" and entry["action"] == "deploy" and "timestamp" in entry


# ---------------------------------------------------------------- Model Registry

def test_previous_version():
    registry = load("model_registry")
    assert registry.previous_version(["1", "2", "3", "10"], "10") == "3"
    assert registry.previous_version(["1", "2"], "1") is None
    assert registry.previous_version(["1", "2"], None) == "2"


def test_registry_promote_and_rollback(monkeypatch, tmp_path, capsys):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    registry = load("model_registry")
    c = registry.client()
    c.create_registered_model(registry.REGISTERED_NAME)
    for score in ("0.60", "0.63", "0.62"):
        v = c.create_model_version(registry.REGISTERED_NAME, source=str(tmp_path), run_id=None)
        c.set_model_version_tag(registry.REGISTERED_NAME, v.version, "test_mAP50_95", score)

    assert registry.set_production(c, "3") == 0
    assert registry.current_production(c) == "3"
    assert registry.rollback(c, None) == 0
    assert registry.current_production(c) == "2"
    tags = c.get_model_version(registry.REGISTERED_NAME, "2").tags
    assert tags["promoted_from"] == "3" and "promoted_at" in tags
    assert registry.rollback(c, "1") == 0 and registry.current_production(c) == "1"
    assert registry.rollback(c, None) == 1                         # plus rien d'antérieur
    assert registry.set_production(c, "9") == 1                    # version inconnue
    assert registry.show(c) == 0
    assert "production" in capsys.readouterr().out
