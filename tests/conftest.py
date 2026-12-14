"""Fixtures : un mini-dataset YOLO créé à la volée, pour tester le code de données sans les 650 Mo d'images."""
import random

import pytest
import yaml
from PIL import Image, ImageDraw

NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person",
         "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]


def make_image(path, seed, size=(200, 160)):
    """Image distincte pour chaque graine (formes aléatoires), donc des pHash éloignés."""
    rng = random.Random(seed)
    img = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    draw = ImageDraw.Draw(img)
    for _ in range(12):
        x0, y0 = rng.randrange(size[0]), rng.randrange(size[1])
        draw.rectangle([x0, y0, x0 + rng.randrange(10, 80), y0 + rng.randrange(10, 80)],
                       fill=tuple(rng.randrange(256) for _ in range(3)))
    img.save(path)
    return path


@pytest.fixture
def raw_dataset(tmp_path):
    """Dataset brut au format Ultralytics avec des défauts connus, dans un sous-dossier comme le vrai."""
    root = tmp_path / "raw" / "construction-ppe"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": dict(enumerate(NAMES))}))

    make_image(root / "images/train/a.jpg", 1)
    (root / "labels/train/a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "0 0.5 0.5 0.2 0.2\n"      # doublon
        "6 0.3 0.3 0.001 0.001\n"  # boîte minuscule (< 4 px)
        "1 0.2 0.2 0.1\n"          # ligne invalide (4 valeurs)
        "42 0.5 0.5 0.1 0.1\n")    # classe inconnue -> invalide
    make_image(root / "images/train/b.jpg", 2)  # image sans label
    (root / "labels/train/orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n")  # label sans image
    (root / "images/train/broken.jpg").write_bytes(b"pas une image")  # image corrompue
    make_image(root / "images/val/a.jpg", 3)  # même nom que train/a.jpg : doit être renommée
    (root / "labels/val/a.txt").write_text("7 0.5 0.5 0.3 0.3\n")
    return tmp_path / "raw"


@pytest.fixture
def processed_dataset(tmp_path):
    """Dataset déjà découpé (sortie de split.py) : 4 images de train dont 2 avec une classe rare."""
    root = tmp_path / "processed"
    labels = {
        "train": {"t1": "0 0.5 0.5 0.2 0.2\n6 0.2 0.2 0.1 0.1\n",  # helmet + no_helmet (rare)
                  "t2": "2 0.5 0.5 0.4 0.6\n",                     # vest
                  "t3": "7 0.5 0.4 0.1 0.1\n5 0.5 0.5 0.4 0.9\n",  # no_goggle (rare) + Person
                  "t4": "10 0.5 0.5 0.8 0.5\n"},                   # forklift
        "val": {"v1": "0 0.5 0.5 0.2 0.2\n"},
        "test": {"s1": "8 0.5 0.5 0.1 0.1\n"},
    }
    for i, (split, files) in enumerate(labels.items()):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for j, (stem, text) in enumerate(files.items()):
            make_image(root / "images" / split / f"{stem}.jpg", 10 * i + j)
            (root / "labels" / split / f"{stem}.txt").write_text(text)
    (root / "data.yaml").write_text(yaml.safe_dump({
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(NAMES))}, sort_keys=False))
    return root
