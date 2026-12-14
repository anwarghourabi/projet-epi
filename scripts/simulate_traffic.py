"""Envoie des images à l'API pour la démo du monitoring.

    python scripts/simulate_traffic.py               # 100 images de test, conditions normales
    python scripts/simulate_traffic.py --darken 0.5  # images 2 fois plus sombres : chantier la nuit (drift)
    python scripts/simulate_traffic.py --errors 0.2  # 20 % de fichiers invalides : le taux d'erreur monte

Ensuite : python -m src.monitoring.drift --pushgateway localhost:9091, puis Grafana (http://localhost:3000).
"""
from __future__ import annotations

import argparse
import io
import random
import time
from pathlib import Path

import httpx
from PIL import Image, ImageEnhance


def prepare(path: Path, darken: float, blur: bool) -> bytes:
    image = Image.open(path).convert("RGB")
    if darken:
        image = ImageEnhance.Brightness(image).enhance(1 - darken)
        image = ImageEnhance.Contrast(image).enhance(1 - darken / 2)
    if blur:
        from PIL import ImageFilter
        image = image.filter(ImageFilter.GaussianBlur(4))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--images", type=Path, default=Path("data/processed/images/test"))
    p.add_argument("-n", type=int, default=100, help="nombre de requêtes")
    p.add_argument("--darken", type=float, default=0.0, help="0 = normal, 0.5 = deux fois plus sombre")
    p.add_argument("--blur", action="store_true", help="images floues (caméra sale)")
    p.add_argument("--errors", type=float, default=0.0, help="part de fichiers invalides envoyés")
    p.add_argument("--delay", type=float, default=0.0, help="pause entre deux requêtes (s)")
    args = p.parse_args()

    files = sorted(f for f in args.images.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"aucune image dans {args.images} : lancer `dvc pull data/processed`")
    rng = random.Random(0)
    stats = {"ok": 0, "erreurs": 0, "alertes": 0}
    with httpx.Client(base_url=args.api, timeout=60) as client:
        for i in range(args.n):
            if rng.random() < args.errors:
                payload = ("corrompu.jpg", b"ceci n'est pas une image", "image/jpeg")
            else:
                f = files[i % len(files)]
                payload = (f.name, prepare(f, args.darken, args.blur), "image/jpeg")
            r = client.post("/predict", files={"file": payload})
            if r.status_code == 200:
                stats["ok"] += 1
                stats["alertes"] += sum(a["count"] for a in r.json()["alerts"])
            else:
                stats["erreurs"] += 1
            print(f"\r{i + 1}/{args.n}  {stats}", end="", flush=True)
            time.sleep(args.delay)
    print()


if __name__ == "__main__":
    main()
