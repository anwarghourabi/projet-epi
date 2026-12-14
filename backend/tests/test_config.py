"""Lecture de configs/api.yaml et priorité des variables d'environnement."""
from pathlib import Path

import backend.app.main as main


def test_defaults_from_yaml(tmp_path, monkeypatch):
    cfg_file = tmp_path / "api.yaml"
    cfg_file.write_text("conf_threshold: 0.4\nmodel_path: models/autre.onnx\n")
    monkeypatch.delenv("CONF_THRESHOLD", raising=False)
    monkeypatch.delenv("MODEL_PATH", raising=False)
    cfg = main.load_config(cfg_file)
    assert float(cfg["conf_threshold"]) == 0.4
    assert Path(cfg["model_path"]).parts[-2:] == ("models", "autre.onnx")   # rendu absolu depuis la racine
    assert Path(cfg["model_path"]).is_absolute()
    assert float(cfg["iou_threshold"]) == 0.7                 # valeur par défaut gardée


def test_env_overrides_yaml(tmp_path, monkeypatch):
    cfg_file = tmp_path / "api.yaml"
    cfg_file.write_text("conf_threshold: 0.4\n")
    monkeypatch.setenv("CONF_THRESHOLD", "0.6")
    assert float(main.load_config(cfg_file)["conf_threshold"]) == 0.6


def test_missing_file_uses_defaults(tmp_path):
    assert float(main.load_config(tmp_path / "absent.yaml")["max_upload_mb"]) == 10


def test_repo_config_is_valid():
    cfg = main.load_config()
    assert 0 < float(cfg["conf_threshold"]) < 1 and 0 < float(cfg["iou_threshold"]) <= 1
