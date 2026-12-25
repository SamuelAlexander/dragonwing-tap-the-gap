#!/usr/bin/env python3
"""Rendered frames to an MP4 with the tiny "Rendered" label on every frame.

    python scripts/sim3d/encode.py data/sim/clip1 media/fit-gear-test.mp4
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from label import stamp  # noqa: E402

files = sorted(Path(sys.argv[1]).glob("[0-9]*.png"))
numbers = [int(f.stem) for f in files]
if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
    raise SystemExit("frames are missing")
w, h = Image.open(files[0]).size
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-",
                        "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", sys.argv[2]],
                       stdin=subprocess.PIPE)
for f in files:
    out.stdin.write(np.asarray(stamp(Image.open(f), "Rendered")).tobytes())
out.stdin.close()
if out.wait():
    raise SystemExit("ffmpeg failed")
print(sys.argv[2], len(files), "frames", len(files) / 24, "s")
