"""Tests unitaires du découpage sans fuite (src/data/split.py), sur un mini-dataset."""
import shutil

import yaml
from PIL import Image

from src.data.clean import clean
from src.data.split import group_near_duplicates, split
from tests.conftest import make_image

PARAMS = {"seed": 42, "val_ratio": 0.2, "test_ratio": 0.2, "phash_threshold": 4}


def test_near_duplicates_are_grouped(tmp_path):
    a = make_image(tmp_path / "a.jpg", 1)
    b = tmp_path / "b.jpg"
    Image.open(a).resize((190, 152)).save(b)        # même scène, légèrement redimensionnée
    c = make_image(tmp_path / "c.jpg", 99)          # autre scène
    groups = sorted(sorted(p.name for p in g) for g in group_near_duplicates([a, b, c], 4))
    assert groups == [["a.jpg", "b.jpg"], ["c.jpg"]]


def test_split_keeps_groups_together(tmp_path):
    clean_dir = tmp_path / "clean"
    (clean_dir / "images").mkdir(parents=True)
    (clean_dir / "labels").mkdir()
    (clean_dir / "classes.yaml").write_text(yaml.safe_dump({"names": ["helmet", "no_helmet"]}))
    for i in range(10):
        make_image(clean_dir / "images" / f"img{i}.jpg", i)
        (clean_dir / "labels" / f"img{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.2 0.2\n")
    shutil.copy(clean_dir / "images/img0.jpg", clean_dir / "images/img0_copy.jpg")  # doublon exact
    shutil.copy(clean_dir / "labels/img0.txt", clean_dir / "labels/img0_copy.txt")

    rep = split(clean_dir, tmp_path / "processed", PARAMS)
    total = sum(s["images"] for s in rep["splits"].values())
    assert total == 11
    where = {s: {p.name for p in (tmp_path / "processed/images" / s).iterdir()} for s in ("train", "val", "test")}
    owner = [s for s, names in where.items() if "img0.jpg" in names]
    assert len(owner) == 1 and "img0_copy.jpg" in where[owner[0]]
    assert (tmp_path / "processed/data.yaml").exists()


def test_split_is_reproducible(tmp_path, raw_dataset):
    clean(raw_dataset, tmp_path / "clean")
    a = split(tmp_path / "clean", tmp_path / "p1", PARAMS)
    b = split(tmp_path / "clean", tmp_path / "p2", PARAMS)
    assert a == b                                    # même graine -> même découpage
