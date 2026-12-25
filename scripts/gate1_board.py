#!/usr/bin/env python3
"""Gate 1, on the board: DINOv2 patch features on the NPU against the CPU, same file.

    python3 scripts/gate1_board.py models/dinov2_vits14_448x448_float.tflite data/gate1 results/gate1
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost.features import PatchFeatures  # noqa: E402


def summary(v):
    return {"mean": round(float(np.mean(v)), 2), "p50": round(float(np.median(v)), 2),
            "p90": round(float(np.percentile(v, 90)), 2)}


def timed(net, image, warm, runs):
    for _ in range(warm):
        net(image)
    whole, invoke = [], []
    for _ in range(runs):
        t = time.perf_counter()
        net(image)
        whole.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        net.net.invoke()
        invoke.append((time.perf_counter() - t) * 1000)
    return {"invoke_ms": summary(invoke), "with_resize_and_copies_ms": summary(whole), "runs": runs}


def main():
    model, images, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(images.glob("*.png"))
    pictures = [cv2.imread(str(f)) for f in files]
    t = time.time()
    npu = PatchFeatures(model, "npu", perf_mode="1", cache_dir=Path.home() / ".cache/ghost-hands")
    npu(pictures[0])
    first = time.time() - t
    cpu = PatchFeatures(model, "cpu", threads=8)
    ops = [op["op_name"] for op in npu.net._get_ops_details()]
    plan = {name: ops.count(name) for name in sorted(set(ops))}
    cos = np.array([(npu(p) * cpu(p)).sum(-1).ravel() for p in pictures])
    result = {
        "model": model.name, "images": len(files), "patches": int(cos.size),
        "cosine": {"median": float(np.median(cos)), "p1": float(np.percentile(cos, 1)),
                   "min": float(cos.min())},
        "graph_ops_after_delegation": plan,
        "npu_first_result_s": round(first, 2),
        "npu_perf_mode_1": timed(npu, pictures[0], 5, 50),
        "cpu_8_threads": timed(cpu, pictures[0], 2, 10),
        "governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
        "soc_c": round(max(int(p.read_text()) for p in
                           Path("/sys/class/thermal").glob("thermal_zone*/temp")) / 1000, 1),
    }
    (out / f"{model.stem}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    del npu


if __name__ == "__main__":
    main()
