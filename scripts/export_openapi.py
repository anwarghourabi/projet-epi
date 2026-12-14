"""Exporte la spécification OpenAPI de l'API dans docs/openapi.json (documentation de l'API, versionnée).

    python scripts/export_openapi.py            # écrit docs/openapi.json
    python scripts/export_openapi.py --check    # code 1 si docs/openapi.json n'est plus à jour (CI)

Le modèle n'est pas chargé : seul le schéma des routes est lu.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "openapi.json"


def spec() -> str:
    from backend.app.main import app
    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="vérifier sans écrire")
    args = parser.parse_args()
    current = spec()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != current:
            print("docs/openapi.json n'est plus à jour : python scripts/export_openapi.py")
            return 1
        print("docs/openapi.json à jour.")
        return 0
    OUT.write_text(current, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)} écrit ({len(json.loads(current)['paths'])} routes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
