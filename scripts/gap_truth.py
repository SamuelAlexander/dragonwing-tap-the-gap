#!/usr/bin/env python3
"""Compare what the app learned with the simulated scene: part mask (IoU) and landing place (pixels).

    python3 scripts/gap_truth.py results/gap/plain [layout folder]

The scene is only exact truth for the plain layout. For the AI-generated clip, which follows it, it is a rough check.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

LAYOUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home() / "Datasets/footage-lab/gear/plain_p8")


def project(p, loc=(-1.35, -4.3, 4.1), look=(.46, .02, .40), lens=52, w=1280, h=720):
    f = np.subtract(look, loc)
    f = f / np.linalg.norm(f)
    r = np.cross(f, (0, 0, 1))
    r = r / np.linalg.norm(r)
    d = np.array(p) * .01 - loc
    k = lens / 36 * w / (d @ f)
    return np.array([w / 2 + d @ r * k, h / 2 - d @ np.cross(r, f) * k])


FACE, FLOOR, ORBIT = 22.0, 12.0, 42.0
pin = (ORBIT * math.cos(math.radians(330)), ORBIT * math.sin(math.radians(330)))
true = project((*pin, FLOOR + 1 + FACE)) - project((143, 4, 6 + FACE))
out = Path(sys.argv[1])
log = json.loads((out / "log.json").read_text())
got = np.array(log["taught"]["shift"])
mask = cv2.imread(str(out / "part.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 127
gear = np.abs(cv2.imread(str(LAYOUT / "mask/0000.png"))[..., 0].astype(int) - 38) < 4
ys, xs = np.nonzero(gear)
res = {"mask_iou": round(float((mask & gear).sum() / (mask | gear).sum()), 3), "shift_true": np.round(true, 1).tolist(),
       "shift_app": got.tolist(), "landing_error_px": round(float(np.linalg.norm(got - true)), 1), "gear_width_px": int(np.ptp(xs) + 1)}
(out / "truth.json").write_text(json.dumps(res, indent=1))
print(res)
