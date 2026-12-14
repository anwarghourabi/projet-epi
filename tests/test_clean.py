"""Tests unitaires du nettoyage (src/data/clean.py)."""
import yaml

from src.data.clean import clean, find_root


def test_find_root_in_subfolder(raw_dataset):
    assert find_root(raw_dataset).name == "construction-ppe"


def test_clean_report_counts_each_defect(raw_dataset, tmp_path):
    rep = clean(raw_dataset, tmp_path / "clean")
    assert rep["images"] == 2                       # train/a et val/a
    assert rep["duplicate_boxes"] == 1
    assert rep["tiny_boxes"] == 1
    assert rep["invalid_lines"] == 2                 # 4 valeurs + classe 42
    assert rep["orphan_labels"] == ["train/orphan.txt"]
    assert rep["images_without_label"] == ["train/b.jpg"]
    assert rep["corrupt_images"] == ["train/broken.jpg"]
    assert rep["boxes"] == 2                         # 1 boîte gardée par image


def test_clean_output_is_valid_yolo(raw_dataset, tmp_path):
    out = tmp_path / "clean"
    clean(raw_dataset, out)
    # Les deux images « a.jpg » ne s'écrasent pas : préfixe du split d'origine
    assert sorted(p.name for p in (out / "images").iterdir()) == ["train_a.jpg", "val_a.jpg"]
    for lab in (out / "labels").glob("*.txt"):
        for line in lab.read_text().splitlines():
            c, *coords = line.split()
            assert 0 <= int(c) < 12 and len(coords) == 4
            assert all(0 <= float(v) <= 1 for v in coords)
    assert len(yaml.safe_load((out / "classes.yaml").read_text())["names"]) == 12


def test_clean_is_idempotent(raw_dataset, tmp_path):
    """Relancer l'étape donne le même résultat (le dossier de sortie est recréé)."""
    out = tmp_path / "clean"
    first = clean(raw_dataset, out)
    second = clean(raw_dataset, out)
    assert first == second
