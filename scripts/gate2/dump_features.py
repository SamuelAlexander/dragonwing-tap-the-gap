#!/usr/bin/env python3
"""Save DINOv2 features of every jig picture (float16), from the NPU or the CPU.

    python scripts/gate2/dump_features.py <model.tflite> <folder of pictures> <out.npy> npu|cpu [part/of]
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghost.features import PatchFeatures  # noqa: E402

SITE = (22, 8, 202, 188)             # x0, y0, x1, y1: the square around the build site

if __name__ == "__main__":
    model, folder, out, backend = sys.argv[1:5]
    net = PatchFeatures(model, backend, cache_dir=Path.home() / ".cache/ghost-hands")
    files = sorted(Path(folder).glob("*.png"))
    x0, y0, x1, y1 = SITE
    feats = np.stack([net(cv2.imread(str(f))[y0:y1, x0:x1]) for f in files]).astype(np.float16)
    np.save(out, feats)
    Path(out).with_suffix(".txt").write_text("\n".join(f.name for f in files) + "\n")
    print(feats.shape, backend)
    del net
