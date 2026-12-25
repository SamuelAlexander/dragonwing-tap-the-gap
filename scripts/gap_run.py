#!/usr/bin/env python3
"""Teach from one video, then watch another. Writes the app's own picture and a line per judged frame.

    python3 scripts/gap_run.py --teach a.mp4 --watch b.mp4 c.mp4 --out results/gap/plain --backend npu
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost.features import PatchFeatures  # noqa: E402
from ghost.gap import Gap  # noqa: E402


def read(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


p = argparse.ArgumentParser()
p.add_argument("--teach", required=True)
p.add_argument("--watch", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", default="models/dinov2_vits14_448x448_float.tflite")
p.add_argument("--backend", default="npu")
p.add_argument("--every", type=int, default=3)
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
net = PatchFeatures(a.model, a.backend, cache_dir=Path.home() / ".cache/ghost-hands" if a.backend == "npu" else None)
t = time.time()
gap = Gap(read(a.teach), net)
taught = {"teach": Path(a.teach).name, "seconds": round(time.time() - t, 2), "source_box": np.round(gap.source.box, 1).tolist(),
          "target_box": np.round(gap.target.box, 1).tolist(), "shift": [int(gap.shift[0]), int(gap.shift[1])], "match": round(gap.shift[2], 3),
          "patches": [int(gap.source.area.mask.sum()), int(gap.target.area.mask.sum())], "backend": a.backend,
          "graph": sorted({o["op_name"] for o in net.net._get_ops_details()})[:12]}
print(json.dumps(taught))
cv2.imwrite(str(out / "part.png"), np.dstack([gap.first, np.uint8(gap.mask * 255)]))
cv2.imwrite(str(out / "change.png"), np.uint8(np.clip(gap.change * 255, 0, 255)))      # a pixel per patch
cv2.imwrite(str(out / "before.png"), gap.first)
cv2.imwrite(str(out / "after.png"), gap.last)
lines, i, ms = [], 0, []
film = cv2.VideoWriter(str(out / "app.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24, gap.first.shape[1::-1])
for name in a.watch:
    gap.new_clip()
    for f in read(name):
        if i % a.every == 0:
            t = time.perf_counter()
            line = gap.look(f, i, a.every)
            ms.append((time.perf_counter() - t) * 1000)
            lines.append({"clip": Path(name).name, **line})
        film.write(gap.draw(f, i))
        i += 1
film.release()
taught["judge_ms"] = {"mean": round(float(np.mean(ms)), 1), "p90": round(float(np.percentile(ms, 90)), 1), "runs": len(ms)}
(out / "log.json").write_text(json.dumps({"taught": taught, "frames": lines}, indent=1))
for x in lines:
    print(x["clip"][:12], x["frame"], x["place"], x["score"], "|", x["origin"], x["origin_score"], "|", x["moved"], "GHOST" if x["ghost"] else "")
print(taught["judge_ms"])
