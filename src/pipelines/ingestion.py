"""Flow d'ingestion : valide les nouvelles images labellisées et les ajoute au dataset versionné.

Entrée : data/incoming/images/*.jpg|png et data/incoming/labels/<même nom>.txt (format YOLO).
Chaque paire est vérifiée (image lisible et assez grande, label présent, 5 valeurs par ligne,
classe connue, coordonnées dans [0, 1]). Les paires valides rejoignent data/raw/<racine>/images/train,
les autres partent dans data/incoming/rejected avec un fichier .reason.txt. Puis `dvc add data/raw`
met à jour data/raw.dvc (à committer) et, si demandé, `dvc push` envoie les images sur DagsHub.

Usage : python -m src.pipelines.ingestion
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image
from prefect import flow, get_run_logger, task

from src.pipelines.common import add_pending_images, dvc, load_config, resolve, status_hooks

IMG_EXT = {".jpg", ".jpeg", ".png"}


def find_raw_root(raw: Path) -> Path:
    """Dossier de data/raw qui contient data.yaml (même règle que src/data/clean.py)."""
    for yml in sorted(raw.rglob("data.yaml")):
        if (yml.parent / "images").is_dir():
            return yml.parent
    raise FileNotFoundError(f"aucun data.yaml avec un dossier images/ sous {raw} : lancer `dvc pull data/raw`")


def class_count(raw_root: Path) -> int:
    names = yaml.safe_load((raw_root / "data.yaml").read_text(encoding="utf-8"))["names"]
    return len(names)


def validate_pair(image: Path, label: Path, n_classes: int, min_size_px: int = 64) -> list[str]:
    """Liste des problèmes d'une paire image + label ; vide si elle est valide."""
    errors = []
    try:
        with Image.open(image) as im:
            im.load()
            if min(im.size) < min_size_px:
                errors.append(f"image trop petite {im.size[0]}x{im.size[1]} (< {min_size_px} px)")
    except Exception as err:
        errors.append(f"image illisible ({type(err).__name__})")
    if not label.exists():
        return errors + ["label absent"]
    for i, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"ligne {i} : {len(parts)} valeurs au lieu de 5")
            continue
        try:
            cls, *coords = int(parts[0]), *map(float, parts[1:])
        except ValueError:
            errors.append(f"ligne {i} : valeur non numérique")
            continue
        if not 0 <= cls < n_classes:
            errors.append(f"ligne {i} : classe {cls} inconnue")
        if not all(0 <= c <= 1 for c in coords) or coords[2] <= 0 or coords[3] <= 0:
            errors.append(f"ligne {i} : coordonnées hors de [0, 1]")
    return errors


@task
def list_incoming(incoming: Path) -> list[Path]:
    images = incoming / "images"
    found = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT) if images.is_dir() else []
    get_run_logger().info("%d nouvelle(s) image(s) dans %s", len(found), images)
    return found


@task
def validate_and_merge(images: list[Path], incoming: Path, rejected: Path, raw_root: Path,
                       split: str, min_size_px: int) -> dict:
    """Déplace chaque paire valide dans data/raw et chaque paire invalide dans rejected/."""
    logger = get_run_logger()
    n_classes = class_count(raw_root)
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    report = {"accepted": [], "rejected": {}}
    for img in images:
        label = incoming / "labels" / f"{img.stem}.txt"
        errors = validate_pair(img, label, n_classes, min_size_px)
        if errors:
            rejected.mkdir(parents=True, exist_ok=True)
            shutil.move(str(img), rejected / img.name)
            if label.exists():
                shutil.move(str(label), rejected / label.name)
            (rejected / f"{img.stem}.reason.txt").write_text("\n".join(errors), encoding="utf-8")
            report["rejected"][img.name] = errors
            logger.warning("refusée : %s (%s)", img.name, "; ".join(errors))
            continue
        name = f"new_{stamp}_{img.stem}"   # préfixe : pas de collision avec les images existantes
        (raw_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (raw_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.move(str(img), raw_root / "images" / split / f"{name}{img.suffix.lower()}")
        shutil.move(str(label), raw_root / "labels" / split / f"{name}.txt")
        report["accepted"].append(name)
    logger.info("%d acceptée(s), %d refusée(s)", len(report["accepted"]), len(report["rejected"]))
    return report


@task(retries=2, retry_delay_seconds=30)
def version_raw_data(raw: Path, push: bool) -> None:
    """Nouvelle version de data/raw dans DVC ; le push réseau est relancé en cas d'erreur."""
    dvc("add", str(raw.relative_to(resolve("."))))
    if push:
        dvc("push", f"{raw.relative_to(resolve('.'))}.dvc")


@flow(name="epi-ingestion", log_prints=True, **status_hooks("ingestion"))
def ingestion_flow(dvc_track: bool = True) -> int:
    """Renvoie le nombre d'images ajoutées au dataset."""
    cfg = load_config()["ingestion"]
    incoming, raw = resolve(cfg["incoming"]), resolve(cfg["raw"])
    images = list_incoming(incoming)
    if not images:
        return 0
    report = validate_and_merge(images, incoming, resolve(cfg["rejected"]), find_raw_root(raw),
                                cfg["split"], cfg["min_size_px"])
    if report["accepted"] and dvc_track:
        version_raw_data(raw, cfg["dvc_push"])
    out = resolve(cfg.get("report", "reports/ingestion.json"))
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "accepted": len(report["accepted"]), **report}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    if report["accepted"]:
        add_pending_images(len(report["accepted"]))
        print(f"{len(report['accepted'])} image(s) ajoutée(s) à {raw}. "
              "À committer : git add data/raw.dvc && git commit, puis dvc push.")
    return len(report["accepted"])


if __name__ == "__main__":
    ingestion_flow()
