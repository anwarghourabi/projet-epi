"""Vérifie qu'une API déployée répond correctement (workflow CD après chaque déploiement, et à la main).

    python scripts/smoke_test.py --api http://localhost:8001 --env staging --version sha-3f2a1bc

Contrôles : /health (modèle chargé, bon environnement, bonne version), /model/metadata,
/predict sur une image générée (contrat de la réponse), latence p95 sur 10 requêtes, /metrics.
Code de sortie 1 au premier échec : le workflow s'arrête et la prod n'est pas touchée.
"""
import argparse
import io
import statistics
import sys
import time

import httpx
from PIL import Image, ImageDraw


def test_image() -> bytes:
    img = Image.new("RGB", (1280, 720), (120, 110, 100))
    ImageDraw.Draw(img).rectangle([500, 200, 700, 600], fill=(240, 200, 30))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"{'OK ' if ok else 'ÉCHEC'}  {label}{'  (' + detail + ')' if detail else ''}")
    if not ok:
        sys.exit(1)


def wait_ready(client: httpx.Client, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            r = client.get("/health")
            if r.status_code == 200:
                return r.json()
        except httpx.TransportError:
            pass
        if time.monotonic() > deadline:
            check(False, "/health répond", f"pas de réponse après {timeout_s:.0f} s")
        time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--env", help="environnement attendu dans /health (dev, staging, production)")
    parser.add_argument("--version", help="version attendue dans /health (ex. sha-3f2a1bc)")
    parser.add_argument("--max-latency-ms", type=float, default=2000, help="p95 maximal de /predict")
    parser.add_argument("--timeout", type=float, default=90, help="attente maximale du démarrage (s)")
    args = parser.parse_args()

    with httpx.Client(base_url=args.api, timeout=30) as client:
        health = wait_ready(client, args.timeout)
        check(health["model_loaded"], "modèle chargé", f"version du modèle {health['model_version']}")
        if args.env:
            check(health.get("environment") == args.env, "environnement", f"{health.get('environment')}")
        if args.version:
            check(health.get("app_version") == args.version, "version de l'image", f"{health.get('app_version')}")

        meta = client.get("/model/metadata")
        check(meta.status_code == 200 and len(meta.json()["classes"]) == 12, "/model/metadata", "12 classes")

        image = test_image()
        timings = []
        for _ in range(10):
            start = time.perf_counter()
            r = client.post("/predict", files={"file": ("smoke.jpg", image, "image/jpeg")})
            timings.append((time.perf_counter() - start) * 1000)
            if r.status_code != 200:
                check(False, "/predict répond 200", f"code {r.status_code} : {r.text[:200]}")
        body = r.json()
        expected = {"detections", "alerts", "compliant", "counts", "image_width", "image_height",
                    "latency_ms", "model_version"}
        check(expected <= set(body), "contrat de /predict", f"{len(body['detections'])} détection(s)")
        p95 = statistics.quantiles(timings, n=20)[-1]
        check(p95 <= args.max_latency_ms, "latence p95", f"{p95:.0f} ms <= {args.max_latency_ms:.0f} ms")

        metrics = client.get("/metrics").text
        check('epi_requests_total{route="/predict",status="200"}' in metrics, "/metrics exposé")
    print("Smoke test réussi.")


if __name__ == "__main__":
    main()
