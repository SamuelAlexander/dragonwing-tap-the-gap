#!/usr/bin/env python3
"""Find the moments when no hand is over the jig, and save the jig as it looks then.

Every video is first lined up with a single reference frame (SIFT points on the printed
markers, homography), because the camera was moved between sessions. Then, for each
frame, skin color inside the jig crop says whether a hand is there. A quiet spell of
at least 0.3 s gives one picture: its middle frame.

    python scripts/gate2/mine_states.py --jobs 4
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from piston import ROOT, assemblies  # noqa: E402

OUT = ROOT / "derived/jig"
REF_TRIAL = 31                       # the first frame of this trial fixes the geometry
CROP = (440, 210, 760, 400)          # x0, y0, x1, y1 in the reference frame, jig plus margin
JIG = (22, 40, 300, 178)             # the jig itself, inside the crop: where a hand would hide it


def frame_at(video, index):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {video}")
    return frame


def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()


def sharpest(video, frames, tries=8):
    """The autofocus takes a while in some recordings, so do not trust the first frame."""
    return max((frame_at(video, int(i)) for i in np.linspace(5, frames - 10, tries)), key=sharpness)


def homography(img, ref):
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.7 * n.distance]
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    err = cv2.perspectiveTransform(src[:, None], h)[:, 0] - dst
    keep = inliers.ravel() > 0
    return h, int(keep.sum()), float(np.median(np.linalg.norm(err[keep], axis=1)))


def skin(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 45, 50), (22, 200, 255)) | cv2.inRange(hsv, (170, 45, 50), (179, 200, 255))
    return cv2.erode(mask, np.ones((3, 3), np.uint8)).mean() / 255.0


def mine(trial, ref_path):
    cv2.setNumThreads(1)
    ref = cv2.imread(str(ref_path))
    h, inliers, err = homography(sharpest(trial["video"], trial["frames"]), ref)
    x0, y0, x1, y1 = CROP
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ h
    size = (x1 - x0, y1 - y0)
    cap = cv2.VideoCapture(str(trial["video"]))
    quiet, spells, i = [], [], 0
    while True:
        if not cap.grab():
            break
        if i % 2:                       # every second frame: 10 looks a second
            i += 1
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        crop = cv2.warpPerspective(frame, shift, size, flags=cv2.INTER_LINEAR)
        if skin(crop[JIG[1]:JIG[3], JIG[0]:JIG[2]]) < 0.002:
            quiet.append((i, crop))
        else:
            if len(quiet) >= 3:
                spells.append((quiet[0][0], quiet[-1][0], quiet[len(quiet) // 2]))
            quiet = []
        i += 1
    if len(quiet) >= 3:
        spells.append((quiet[0][0], quiet[-1][0], quiet[len(quiet) // 2]))
    rows = []
    best = max((sharpness(c) for _, _, (_, c) in spells), default=0)
    for a, b, (mid, crop) in spells:
        if sharpness(crop) < 0.4 * best:
            continue                    # out of focus
        name = f"t{trial['trial']:03d}_f{mid:05d}.png"
        cv2.imwrite(str(OUT / name), crop)
        done = [s for s, _, end in trial["steps"] if end <= b]
        rows.append({"file": name, "trial": trial["trial"], "person": trial["person"],
                     "frame": mid, "from": a, "to": b, "logged_done": done})
    return {"trial": trial["trial"], "frames": i, "inliers": inliers, "error_px": err,
            "steps": trial["steps"], "spells": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--trials", type=int, nargs="*")
    p.add_argument("--again", action="store_true", help="redo trials that are already mined")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    trials = assemblies()
    ref_path = OUT.parent / "reference.png"
    cv2.imwrite(str(ref_path), frame_at(next(t["video"] for t in trials if t["trial"] == REF_TRIAL), 5))
    trials = [t for t in trials if (not a.trials or t["trial"] in a.trials) and t["video"].exists()
              and (a.again or not (OUT.parent / f"trial_{t['trial']:03d}.json").exists())]
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(mine, trials, [ref_path] * len(trials)):
            (OUT.parent / f"trial_{r['trial']:03d}.json").write_text(json.dumps(r, indent=1))
            print(f"trial {r['trial']:3d}: {r['frames']} frames, {r['inliers']} matched points, "
                  f"{r['error_px']:.2f} px, {len(r['spells'])} quiet spells", flush=True)


if __name__ == "__main__":
    main()
