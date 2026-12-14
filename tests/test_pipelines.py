"""Flows Prefect (src/pipelines/) : validation des données, décision de promotion, enchaînements.

Les commandes lourdes (dvc repro, dvc pull, retour arrière) sont remplacées par des tâches factices :
on teste la logique des flows, pas l'entraînement.
"""
import json
import os

import pytest
import yaml

pytest.importorskip("prefect", reason="pip install -r requirements-pipelines.txt (job CI « Tests pipelines Prefect »)")
from prefect import task  # noqa: E402
from prefect.testing.utilities import prefect_test_harness  # noqa: E402

from src.pipelines import common, ingestion, monitoring, training  # noqa: E402
from tests.conftest import NAMES, make_image  # noqa: E402

os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
CRITERIA = yaml.safe_load(open("configs/success_criteria.yaml"))
GOOD = {"test_mAP50_95": 0.65, "test_mAP50": 0.85, "test_precision": 0.9, "test_recall": 0.8,
        "onnx_mAP50_95": 0.64, "latency_ms_onnx_fp32": 400}


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PUSHGATEWAY", "")                       # pas de Pushgateway pendant les tests
    monkeypatch.delenv("GITHUB_CT_TOKEN", raising=False)        # jamais d'appel réel à GitHub
    monkeypatch.setattr(common, "STATE_PATH", tmp_path / "state.json")


@pytest.fixture
def ingestion_dirs(tmp_path, monkeypatch):
    raw_root = tmp_path / "raw" / "construction-ppe"
    (raw_root / "images" / "train").mkdir(parents=True)
    (raw_root / "data.yaml").write_text(yaml.safe_dump({"names": dict(enumerate(NAMES))}))
    incoming = tmp_path / "incoming"
    (incoming / "images").mkdir(parents=True)
    (incoming / "labels").mkdir()
    cfg = common.load_config()
    cfg["ingestion"].update(incoming=str(incoming), rejected=str(incoming / "rejected"), raw=str(tmp_path / "raw"),
                            report=str(tmp_path / "ingestion.json"))
    monkeypatch.setattr(ingestion, "load_config", lambda: cfg)
    return incoming, raw_root


# --- validation d'une paire image + label -----------------------------------------------------

def test_validate_pair_accepts_valid(tmp_path):
    img = make_image(tmp_path / "a.jpg", 1)
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n11 0.1 0.1 0.05 0.05\n")
    assert ingestion.validate_pair(img, tmp_path / "a.txt", len(NAMES)) == []


@pytest.mark.parametrize("label,expected", [
    (None, "label absent"),
    ("0 0.5 0.5 0.2\n", "4 valeurs"),
    ("12 0.5 0.5 0.2 0.2\n", "classe 12 inconnue"),
    ("0 1.5 0.5 0.2 0.2\n", "hors de [0, 1]"),
    ("x 0.5 0.5 0.2 0.2\n", "non numérique"),
])
def test_validate_pair_rejects(tmp_path, label, expected):
    img = make_image(tmp_path / "a.jpg", 1)
    if label is not None:
        (tmp_path / "a.txt").write_text(label)
    errors = ingestion.validate_pair(img, tmp_path / "a.txt", len(NAMES))
    assert any(expected in e for e in errors), errors


def test_validate_pair_rejects_broken_and_tiny_images(tmp_path):
    (tmp_path / "broken.jpg").write_bytes(b"pas une image")
    (tmp_path / "broken.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    assert "illisible" in ingestion.validate_pair(tmp_path / "broken.jpg", tmp_path / "broken.txt", 12)[0]
    tiny = make_image(tmp_path / "tiny.jpg", 1, size=(40, 30))
    assert "trop petite" in ingestion.validate_pair(tiny, tmp_path / "broken.txt", 12)[0]


# --- flow d'ingestion ----------------------------------------------------------------------------

def test_ingestion_flow_merges_valid_and_quarantines_invalid(ingestion_dirs):
    incoming, raw_root = ingestion_dirs
    for i in range(3):
        make_image(incoming / "images" / f"ok{i}.jpg", i)
        (incoming / "labels" / f"ok{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    make_image(incoming / "images" / "bad.jpg", 9)
    (incoming / "labels" / "bad.txt").write_text("99 0.5 0.5 0.2 0.2\n")

    assert ingestion.ingestion_flow(dvc_track=False) == 3
    assert len(list((raw_root / "images" / "train").glob("new_*.jpg"))) == 3
    assert len(list((raw_root / "labels" / "train").glob("new_*.txt"))) == 3
    assert not list((incoming / "images").iterdir())
    assert "classe 99" in (incoming / "rejected" / "bad.reason.txt").read_text()
    assert common.pending_images() == 3


def test_ingestion_flow_without_new_images(ingestion_dirs):
    assert ingestion.ingestion_flow(dvc_track=False) == 0


# --- décision de promotion -----------------------------------------------------------------------

def test_check_criteria():
    assert training.check_criteria(GOOD, CRITERIA) == []
    bad = {**GOOD, "test_recall": 0.5, "latency_ms_onnx_fp32": 2000}
    failures = training.check_criteria(bad, CRITERIA)
    assert len(failures) == 2 and any("test_recall" in f for f in failures)
    assert "test_mAP50 absent" in training.check_criteria({k: v for k, v in GOOD.items() if k != "test_mAP50"},
                                                          CRITERIA)


@pytest.mark.parametrize("candidate,production,promoted", [
    (GOOD, {"test_mAP50_95": 0.629}, True),                      # meilleur et conforme
    (GOOD, None, True),                                         # pas encore de modèle en production
    ({**GOOD, "test_mAP50_95": 0.62}, {"test_mAP50_95": 0.629}, False),  # conforme mais moins bon
    ({**GOOD, "test_precision": 0.5}, {"test_mAP50_95": 0.1}, False),    # meilleur mais non conforme
])
def test_decide(candidate, production, promoted):
    assert training.decide(candidate, production, CRITERIA, "test_mAP50_95")[0] is promoted


# --- flow d'entraînement (commandes lourdes remplacées) -----------------------------------------

@pytest.fixture
def fake_training(monkeypatch):
    calls = []

    def fake(name, value=None):
        @task(name=name)
        def _t(*args, **kwargs):
            calls.append(name)
            return value
        return _t

    monkeypatch.setattr(training, "production_alias", fake("production_alias", "4"))
    monkeypatch.setattr(training, "production_metrics", lambda: {"test_mAP50_95": 0.629})
    monkeypatch.setattr(training, "pull_data", fake("pull"))
    monkeypatch.setattr(training, "apply_overrides", fake("overrides"))
    monkeypatch.setattr(training, "rollback", fake("rollback"))
    monkeypatch.setattr(training, "resolve", lambda p: common.STATE_PATH.parent / "last_training.json")
    return calls, lambda metrics: monkeypatch.setattr(training, "repro", fake("repro", metrics))


def test_training_skipped_without_new_images(fake_training):
    calls, set_metrics = fake_training
    result = training.training_flow(ingest=False)
    assert result["retrained"] is False and calls == []


def test_training_promotes_better_model(fake_training):
    calls, set_metrics = fake_training
    set_metrics({**GOOD, "test_mAP50_95": 0.66})
    result = training.training_flow(ingest=False, force=True)
    assert result["promoted"] is True
    assert "rollback" not in calls and calls[-1] == "repro"
    assert common.pending_images() == 0


def test_training_rolls_back_weak_model(fake_training):
    calls, set_metrics = fake_training
    common.add_pending_images(25)
    set_metrics({**GOOD, "test_mAP50_95": 0.30, "test_mAP50": 0.5})   # ex. entraînement de démo
    result = training.training_flow(ingest=False, quick=True)
    assert result["promoted"] is False and "critères" in result["reason"]
    assert calls == ["production_alias", "pull", "overrides", "repro", "rollback"]


def test_training_rolls_back_when_repro_fails(fake_training, monkeypatch):
    calls, _ = fake_training

    @task
    def broken(timeout_h):
        raise common.CommandError("dvc repro a échoué")

    monkeypatch.setattr(training, "repro", broken)
    state = training.training_flow(ingest=False, force=True, return_state=True)
    assert state.is_failed() and calls[-1] == "rollback"


# --- flow de surveillance ------------------------------------------------------------------------

def drift_result(drift: bool) -> dict:
    return {"n_images": 100, "dataset_drift": drift, "drift_share": 0.75 if drift else 0.0,
            "columns": {"brightness": {"score": 3.0 if drift else 0.1, "threshold": 0.3, "drift": drift}}}


@pytest.mark.parametrize("drift,retrain,expected", [(True, True, True), (True, False, False), (False, True, False)])
def test_monitoring_triggers_retraining_on_drift(monkeypatch, drift, retrain, expected):
    launched = []
    monkeypatch.setattr(monitoring, "detect_drift", task(lambda *a: drift_result(drift)))
    monkeypatch.setattr(monitoring, "training_flow", lambda **kw: launched.append(kw) or {"promoted": False})
    result = monitoring.monitoring_flow(retrain_on_drift=retrain)
    assert result["retrained"] is expected
    assert launched == ([{"quick": False, "force": True}] if expected else [])


class FakeResponse:
    status = 204

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize("token,expected", [("ghp_test", True), (None, False)])
def test_monitoring_dispatches_github_ct_on_drift(monkeypatch, token, expected):
    sent = []
    if token:
        monkeypatch.setenv("GITHUB_CT_TOKEN", token)
    else:
        monkeypatch.delenv("GITHUB_CT_TOKEN", raising=False)
    monkeypatch.setattr(monitoring, "detect_drift", task(lambda *a: drift_result(True)))
    monkeypatch.setattr(monitoring.urllib.request, "urlopen", lambda req, timeout: sent.append(req) or FakeResponse())
    result = monitoring.monitoring_flow(retrain_on_drift=False)
    assert result["github_ct"] is expected
    if expected:
        req = sent[0]
        assert req.full_url == "https://api.github.com/repos/anwarghourabi/projet-epi/dispatches"
        assert req.get_header("Authorization") == "Bearer ghp_test"
        assert json.loads(req.data)["event_type"] == "drift-detected"
    else:
        assert sent == []


def test_monitoring_without_prediction_log(monkeypatch, tmp_path):
    cfg = common.load_config()
    cfg["monitoring"]["log"] = str(tmp_path / "absent.jsonl")
    monkeypatch.setattr(monitoring, "load_config", lambda: cfg)
    assert monitoring.monitoring_flow() == {"drift": False, "retrained": False}


def test_monitoring_can_analyse_the_production_log(monkeypatch):
    seen = []
    monkeypatch.setattr(monitoring, "detect_drift", task(lambda ref, log, *a: seen.append(log) or drift_result(False)))
    monitoring.monitoring_flow(log="logs/production/predictions.jsonl")
    monitoring.monitoring_flow()
    assert seen == ["logs/production/predictions.jsonl", common.load_config()["monitoring"]["log"]]


def test_serve_declares_production_drift_deployment():
    from src.pipelines.serve import deployments
    by_name = {d.name: d for d in deployments()}
    assert set(by_name) == {"ingestion-horaire", "reentrainement-hebdo", "drift-quotidien", "drift-prod", "demo-rapide"}
    assert by_name["drift-prod"].parameters == {"log": "logs/production/predictions.jsonl"}


def test_pipeline_config_schedules_are_valid():
    from prefect.client.schemas.schedules import CronSchedule

    cfg = common.load_config()
    for cron in cfg["schedules"].values():
        CronSchedule(cron=cron)   # lève une erreur si l'expression est invalide
    assert set(cfg["training"]["quick_overrides"]) <= set(yaml.safe_load(open("params.yaml"))["train"])
    json.dumps(cfg)
