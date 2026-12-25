"""Reads the Fraunhofer piston set: which recording holds which trial, and its logged steps.

Data: https://huggingface.co/datasets/fhi/piston-assembly-recordings and
.../piston-assembly-study (MIT). A frame number in the log is a frame number in the video.
"""

import csv
import json
from pathlib import Path

ROOT = Path.home() / "Datasets/piston-assembly"
STEPS = {
    "A01": "tie-rod nuts", "A02": "rear cover", "A03": "cylinder tube",
    "A04": "piston rod", "A05": "piston", "A06": "mounting screw",
    "A07": "subassembly in", "A08": "front cover", "A09": "tie rods",
    "A10": "tie rods tight", "A11": "top bolt",
}


def assemblies():
    """[{trial, person, video, frames, steps: [(step id, first frame, last frame)]}]"""
    out = []
    with open(ROOT / "piston-assembly-recordings/trial_recordings.csv") as f:
        rows = [r for r in csv.DictReader(f)
                if r["task_type"] == "assembly" and r["valid_trial"] == "True"]
    used = {}
    for r in rows:
        used.setdefault(r["recording_path"], []).append(r["trial_id"])
    for r in rows:
        if len(used[r["recording_path"]]) > 1:
            continue                    # the table lists this file twice: unclear whose it is
        trial = int(r["trial_id"])
        meta = json.loads((ROOT / f"piston-assembly-study/experiments/trial_{trial:04d}"
                           / "metadata.json").read_text())
        steps = [(d["stage"][:3], d["segment"]["start_frame"], d["segment"]["end_frame"])
                 for d in meta.get("fsm_decisions", [])
                 if d["segment"].get("start_frame") is not None]
        out.append({"trial": trial, "person": int(r["participant_id"]),
                    "video": ROOT / "piston-assembly-recordings" / r["recording_path"],
                    "frames": int(r["frame_count"]), "steps": steps})
    return out
