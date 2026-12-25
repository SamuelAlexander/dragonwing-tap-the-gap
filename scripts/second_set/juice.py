#!/usr/bin/env python3
"""Second public set, part 1: a label missing from a bottle (MVTec LOCO juice_bottle).

The frozen check is imported and called with its defaults; nothing here may change it.
before = a bottle with that label missing, after = a good training picture, live = every other
labeled picture with the same juice. Every such pair takes its turn as the only reference.

    python scripts/second_set/juice.py as-shot results/second-set/juice-as-shot.json
    python scripts/second_set/juice.py aligned results/second-set/juice-aligned.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from loco import features, folder, labeled
from ghost.check import judge, step_area

TOP, SIDE = 640, 800                    # the crop: full width, from the shoulder to the base
K = SIDE / 32                           # picture pixels per patch
ZONE = np.zeros((32, 32), bool)
ZONE[1:31, 5:27] = True                 # the bottle's body, drawn on training pictures
AFTERS = 8                              # good references per juice
STEPS = {"top label": "missing_top_label", "bottom label": "missing_bottom_label"}
WRONG = {"swapped_labels": "swapped labels", "wrong_juice_type": "label of another juice"}


def middle(img):
    """Column of the bottle's middle, from its outline."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 3)[700:1400] > 30
    cols = np.nonzero(g.mean(0) > 0.5)[0]
    return (cols[0] + cols[-1]) / 2


def juice(img):
    """0 orange, 1 banana, 2 cherry: the liquid between the two labels."""
    b, g, r = np.median(img[1030:1180, 340:460].reshape(-1, 3), 0)
    return 2 if g < 0.6 * r else 1 if b > 0.6 * r else 0


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    root = folder("juice_bottle")
    items = [(p, []) for p in sorted((root / "train/good").glob("*.png"))]
    train = len(items)
    items += [(p, []) for p in sorted((root / "test/good").glob("*.png"))]
    keep = set(STEPS.values()) | set(WRONG)
    items += [(p, b) for p, b in labeled("juice_bottle") if b and {x[0] for x in b} <= keep]
    rows, per = [], Counter()
    for i, (p, boxes) in enumerate(items):
        if i < train and i % 5:
            continue                    # every fifth training picture is plenty
        img = cv2.imread(str(p))
        kind = juice(img)
        if i < train:
            per[kind] += 1
            if per[kind] > AFTERS:
                continue
        dx = int(round(middle(img) - SIDE / 2)) if mode == "aligned" else 0
        shift = np.float32([[1, 0, -dx], [0, 1, -TOP]])
        rows.append({"key": f"{p.parent.name}/{p.stem}", "juice": kind, "train": i < train, "boxes": boxes,
                     "dx": dx, "names": {b[0] for b in boxes},
                     "crop": lambda p=p, s=shift: cv2.warpAffine(cv2.imread(str(p)), s, (SIDE, SIDE))})
    f = features(f"juice-{mode}", [(r["key"], r["crop"]) for r in rows])
    live = [r for r in rows if not r["train"]]
    result = {"mode": mode, "pictures": {
        "good": sum(not r["names"] for r in live),
        **{n: sum(n in r["names"] for r in live) for n in keep}}}
    for step, missing in STEPS.items():
        tally, place, refs, no_area = defaultdict(Counter), [0, 0], 0, 0
        per_ref = []
        for b in (r for r in live if r["names"] == {missing}):
            for a in (r for r in rows if r["train"] and r["juice"] == b["juice"]):
                pair = f[b["key"]], f[a["key"]]
                area = step_area(*pair, ZONE)
                refs += 1
                no_area += not area.mask.any()
                mine = Counter()
                for r in live:
                    if r is b or r["juice"] != b["juice"]:
                        continue
                    odd = r["names"] & set(WRONG)
                    if odd:
                        kind = WRONG[odd.pop()]
                        if kind == "label of another juice" and step == "bottom label":
                            kind = "fitted"             # only the fruit label is wrong there
                    else:
                        kind = "missing" if missing in r["names"] else "fitted"
                    verdict, _, peak = judge(f[r["key"]], *pair, area)
                    tally[kind][verdict] += 1
                    if kind in ("missing", "fitted"):
                        mine[kind, verdict == "done"] += 1
                    if kind == "missing" and verdict in ("missing", "wrong"):
                        x0, y0, x1, y1 = next(x[1:] for x in r["boxes"] if x[0] == missing)
                        y, x = peak
                        place[1] += 1
                        place[0] += ((x0 - r["dx"]) / K - 2 <= x <= (x1 - r["dx"]) / K + 1
                                     and (y0 - TOP) / K - 2 <= y <= (y1 - TOP) / K + 1)
                per_ref.append(mine["missing", False] / max(1, mine["missing", False] + mine["missing", True]))
        m, g = tally["missing"], tally["fitted"]
        nm, ng = sum(m.values()), sum(g.values())
        result[step] = {"references": refs, "references_without_area": no_area, "missing_checks": nm,
                        "found": (m["missing"] + m["wrong"]) / nm, "missed": m["done"] / nm,
                        "fitted_checks": ng, "false_alarm": (g["missing"] + g["wrong"]) / ng,
                        "cannot_tell": (m["cannot tell"] + g["cannot tell"]) / (nm + ng),
                        "right_place": place[0] / max(1, place[1]),
                        "wrong_accepted": {w: tally[w]["done"] / sum(tally[w].values())
                                           for w in WRONG.values() if tally[w]},
                        "verdicts": {k: dict(v) for k, v in tally.items()},
                        "worst_reference_not_accepted": min(per_ref)}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
