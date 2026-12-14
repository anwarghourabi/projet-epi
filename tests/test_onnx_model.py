"""Vérifie le vrai modèle exporté (models/best.onnx) : il se charge, connaît les 12 classes et sort le bon format."""
import ast
from pathlib import Path

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")
MODEL = Path("models/best.onnx")


@pytest.mark.skipif(not MODEL.exists(), reason="lancer `dvc pull models/best.onnx` d'abord")
def test_onnx_model_loads_and_predicts():
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    names = ast.literal_eval(meta["names"])
    assert len(names) == 12 and "no_helmet" in names.values()
    size = ast.literal_eval(meta["imgsz"])[0]
    x = np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    assert out.shape[:2] == (1, 4 + 12)              # 4 coordonnées + 1 score par classe
    assert np.isfinite(out).all()
