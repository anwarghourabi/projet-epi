"""Tests unitaires de l'accès au dataset et du sur-échantillonnage (src/data/dataset.py)."""
from pathlib import Path

import yaml

import src.data.dataset as dataset


def test_class_names_and_stats(processed_dataset):
    assert dataset.class_names(processed_dataset)[6] == "no_helmet"
    stats = dataset.split_stats(processed_dataset)
    assert stats["train"]["images"] == 4
    assert stats["train"]["boxes"]["no_helmet"] == 1
    assert stats["test"]["boxes"] == {"no_gloves": 1}


def test_oversample_copies_only_rare_images(processed_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "OVERSAMPLED", tmp_path / "oversample")
    path, copied = dataset.oversampled_data_yaml(2, root=processed_dataset)
    assert copied == 4                               # t1 et t3, 2 fois chacune
    copies = sorted(p.stem for p in (tmp_path / "oversample/labels/train").iterdir())
    assert copies == ["t1_os1", "t1_os2", "t3_os1", "t3_os2"]
    cfg = yaml.safe_load(open(path))
    assert len(cfg["train"]) == 2                    # dossier d'origine + copies
    assert Path(cfg["val"]).parts[-2:] == ("images", "val")
    assert Path(cfg["test"]).parts[-2:] == ("images", "test")


def test_oversample_zero_adds_nothing(processed_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "OVERSAMPLED", tmp_path / "oversample")
    _, copied = dataset.oversampled_data_yaml(0, root=processed_dataset)
    assert copied == 0
