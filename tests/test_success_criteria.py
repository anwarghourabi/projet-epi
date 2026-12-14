"""Le modèle produit par `dvc repro` respecte-t-il les critères de succès (configs/success_criteria.yaml) ?

reports/metrics.json est versionné dans Git (cache: false dans dvc.yaml), donc ce test tourne aussi dans la CI.
"""
import json
from pathlib import Path

import pytest
import yaml

METRICS = Path("reports/metrics.json")
CRITERIA = yaml.safe_load(Path("configs/success_criteria.yaml").read_text())


@pytest.mark.skipif(not METRICS.exists(), reason="lancer `dvc repro evaluate` d'abord")
@pytest.mark.parametrize("bound,key", [("min", k) for k in CRITERIA["min"]] + [("max", k) for k in CRITERIA["max"]])
def test_metric_meets_criterion(bound, key):
    metrics = json.loads(METRICS.read_text())
    assert key in metrics, f"{key} absent de {METRICS}"
    limit = CRITERIA[bound][key]
    if bound == "min":
        assert metrics[key] >= limit, f"{key} = {metrics[key]} < {limit}"
    else:
        assert metrics[key] <= limit, f"{key} = {metrics[key]} > {limit}"
