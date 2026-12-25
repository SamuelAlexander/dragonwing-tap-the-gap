"""Shared by the second-set tests: MVTec LOCO pictures, their labels, cached features.

Data: https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad (CC BY-NC-SA 4.0), not in this repo.
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path.home() / "Datasets/mvtec-loco"
MODEL = Path(__file__).resolve().parents[2] / "models/dinov2_vits14_448x448_float.tflite"


def folder(category):
    return ROOT / f"{category}.new" / category


def labeled(category):
    """[(picture, [(defect name, x0, y0, x1, y1)])] for the logical anomalies, from the set's own masks."""
    root = folder(category)
    names = {d["pixel_value"]: d["defect_name"] for d in json.loads((root / "defects_config.json").read_text())}
    out = []
    for d in sorted((root / "ground_truth/logical_anomalies").iterdir()):
        boxes = []
        for g in sorted(d.glob("*.png")):
            m = cv2.imread(str(g), 0)
            for v in np.unique(m[m > 0]):
                ys, xs = np.nonzero(m == v)
                boxes.append((names[int(v)], int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        out.append((root / "test/logical_anomalies" / f"{d.name}.png", boxes))
    return out


def features(tag, crops):
    """Features for [(key, function giving a BGR crop)], cached on disk by the list of keys."""
    keys = [k for k, _ in crops]
    name = f"{tag}-{hashlib.sha1('|'.join(keys).encode()).hexdigest()[:10]}.npy"
    path = ROOT / "derived" / name
    if not path.exists():
        from ghost.features import PatchFeatures
        net = PatchFeatures(MODEL, "cpu")
        feats = np.stack([net(f()) for _, f in crops]).astype(np.float16)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, feats)
    return dict(zip(keys, np.load(path).astype(np.float32)))
