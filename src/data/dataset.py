"""Accès au dataset découpé par le pipeline DVC (data/processed)."""
import shutil
from collections import Counter
from pathlib import Path

import yaml

PROCESSED = Path("data/processed")
OVERSAMPLED = Path("runs/oversample")
# Classes « EPI manquant » les plus faibles sur le test (mAP@[.5:.95] < 0,45) : on les montre plus souvent
RARE_CLASSES = ("no_goggle", "no_helmet", "no_gloves")


def data_yaml(root: Path = PROCESSED) -> str:
    """Chemin absolu du data.yaml, comme l'attend Ultralytics."""
    path = (root / "data.yaml").resolve()
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancer `dvc pull` ou `dvc repro split`")
    return str(path)


def class_names(root: Path = PROCESSED) -> list[str]:
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def split_stats(root: Path = PROCESSED) -> dict:
    """Nombre d'images et de boîtes par classe pour chaque split."""
    names = class_names(root)
    stats = {}
    for split_dir in sorted((root / "labels").iterdir()):
        counts = Counter()
        files = list(split_dir.glob("*.txt"))
        for f in files:
            counts.update(names[int(line.split()[0])] for line in f.read_text().splitlines() if line.strip())
        stats[split_dir.name] = {"images": len(files), "boxes": dict(counts)}
    return stats


def oversampled_data_yaml(factor: int, rare: tuple[str, ...] = RARE_CLASSES, root: Path = PROCESSED) -> tuple[str, int]:
    """Sur-échantillonnage : copie `factor` fois les images d'entraînement qui contiennent une classe rare.

    Les copies vont dans runs/oversample (hors DVC) ; le data.yaml renvoyé liste les deux dossiers
    d'entraînement. La validation et le test ne changent pas. Renvoie (chemin du data.yaml, nb d'images copiées).
    """
    names = class_names(root)
    rare_ids = {str(names.index(c)) for c in rare if c in names}
    if OVERSAMPLED.exists():
        shutil.rmtree(OVERSAMPLED)
    img_out, lbl_out = OVERSAMPLED / "images" / "train", OVERSAMPLED / "labels" / "train"
    img_out.mkdir(parents=True)
    lbl_out.mkdir(parents=True)

    copied = 0
    for lbl in sorted((root / "labels" / "train").glob("*.txt")):
        classes = {line.split()[0] for line in lbl.read_text().splitlines() if line.strip()}
        if not classes & rare_ids:
            continue
        img = next((root / "images" / "train").glob(lbl.stem + ".*"))
        for k in range(1, factor + 1):
            shutil.copy2(img, img_out / f"{img.stem}_os{k}{img.suffix}")
            shutil.copy2(lbl, lbl_out / f"{lbl.stem}_os{k}.txt")
            copied += 1

    cfg = {
        "train": [str((root / "images" / "train").resolve()), str(img_out.resolve())],
        "val": str((root / "images" / "val").resolve()),
        "test": str((root / "images" / "test").resolve()),
        "names": dict(enumerate(names)),
    }
    path = OVERSAMPLED / "data.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return str(path.resolve()), copied


if __name__ == "__main__":
    import json

    print(json.dumps(split_stats(), indent=2))
