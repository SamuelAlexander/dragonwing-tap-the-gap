#!/usr/bin/env python3
"""Second public set, part 2: a pin missing from its compartment, pins lying anywhere (MVTec LOCO pushpins).

A stress test of the frozen check for parts that never look the same twice.
before = the same compartment empty, after = the same compartment in a good training picture,
live = that compartment in other test pictures.

    python scripts/second_set/pins.py results/second-set/pins.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from loco import features, folder, labeled
from ghost.check import judge, step_area

XS, YS, SIDE = (212, 532, 855, 1172, 1494), (217, 516, 805), 320    # compartment middles, crop side
ZONE = np.zeros((32, 32), bool)
ZONE[2:30, 2:30] = True                 # inside the walls
BEFORES, AFTERS, GOODS = 3, 3, 8        # per compartment: empty references, good references, good test pictures


def crop(path, c):
    x, y = XS[c % 5] - SIDE // 2, YS[c // 5] - SIDE // 2
    return cv2.imread(str(path))[y:y + SIDE, x:x + SIDE]


def main():
    root = folder("pushpins")
    after = sorted((root / "train/good").glob("*.png"))[::100][:AFTERS]
    good = sorted((root / "test/good").glob("*.png"))[::138 // GOODS][:GOODS]
    cells = defaultdict(lambda: defaultdict(list))
    for c in range(15):
        cells[c]["after"], cells[c]["good"] = list(after), list(good)
    for p, boxes in labeled("pushpins"):
        for name, x0, y0, x1, y1 in boxes:
            if name == "missing_pushpin":
                col = int(np.argmin([abs((x0 + x1) / 2 - x) for x in XS]))
                row = int(np.argmin([abs((y0 + y1) / 2 - y) for y in YS]))
                cells[row * 5 + col]["empty"].append(p)
    jobs = [(f"{p.parent.name}/{p.stem}#{c}", lambda p=p, c=c: crop(p, c))
            for c in range(15) for part in ("after", "good", "empty") for p in cells[c][part]]
    f = features("pins", jobs)
    tally, refs, none = defaultdict(Counter), 0, 0
    for c in range(15):
        def feat(p):
            return f[f"{p.parent.name}/{p.stem}#{c}"]
        for b in cells[c]["empty"][:BEFORES]:
            for a in cells[c]["after"]:
                area = step_area(feat(b), feat(a), ZONE)
                refs += 1
                none += not area.mask.any()
                for kind, part in (("missing", "empty"), ("fitted", "good")):
                    for p in cells[c][part]:
                        if p != b:
                            tally[kind][judge(feat(p), feat(b), feat(a), area)[0]] += 1
    m, g = tally["missing"], tally["fitted"]
    nm, ng = sum(m.values()), sum(g.values())
    result = {"references": refs, "references_without_area": none,
              "empty_compartments": sum(len(cells[c]["empty"]) for c in range(15)),
              "good_compartments": 15 * len(good), "missing_checks": nm,
              "found": (m["missing"] + m["wrong"]) / nm, "missed": m["done"] / nm, "fitted_checks": ng,
              "false_alarm": (g["missing"] + g["wrong"]) / ng,
              "cannot_tell": (m["cannot tell"] + g["cannot tell"]) / (nm + ng),
              "verdicts": {k: dict(v) for k, v in tally.items()}}
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
