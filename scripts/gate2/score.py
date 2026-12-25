#!/usr/bin/env python3
"""Gate 2: is a missing part found from a single reference build?

Each trial that shows a step's `before` and `after` takes its turn as the only reference.
It is tested on the builds of the other people. Truth is `labels.csv`, set by eye
before any score was seen. The margins are the defaults in ghost/check.py.

The method was tuned on persons 1 to 3 only. Persons 4 to 8 are the test.

    python scripts/gate2/score.py data/feat_npu.npy results/gate2/npu-test.json 4 5 6 7 8
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghost.check import judge, step_area, step_areas  # noqa: E402

HERE = Path(__file__).resolve().parent
ALL4 = "TL TR BL BR"
# where things are in the 180 px build-site picture: x0, y0, x1, y1
CORNERS = {"TL": (77, 69, 97, 89), "TR": (119, 69, 139, 89),
           "BL": (77, 110, 97, 130), "BR": (120, 110, 140, 130)}
SITE, SEAL = (70, 62, 146, 140), (84, 80, 128, 124)
BIG = [  # step, state before, state after, where the part is, its size in patches
    ("rear cover", "nuts4", "rear cover", SITE), ("tube", "rear cover", "tube", SITE),
    ("piston", "tube", "piston", SITE), ("front cover", "piston", "cover0", SITE),
    ("top nut", "cover4", "top nut", SEAL)]
SMALL = [("tie-rod nuts", "empty", "nuts4", ("empty", "nuts")),
         ("tie rods", "cover0", "cover4", ("front cover",))]
WRONG = [("front cover", "wrong cover"), ("front cover", "front cover, no piston"),
         ("piston", "piston without rod"), ("top nut", "top nut, no piston")]


# the build zone, drawn once: the metal block, without the mat or the rod holder on the right
ZONE = np.zeros((32, 32), bool)
ZONE[9:27, 1:28] = True


def state(row):
    s, small = row["state"], row["small_parts_present"]
    if s == "nuts":
        return "nuts4" if small == ALL4 else "nuts some"
    if s == "front cover":
        return {"": "cover0", ALL4: "cover4"}.get(small, "cover some")
    return s


def load(features):
    rows = list(csv.DictReader(open(HERE / "labels.csv")))
    names = Path(features).with_suffix(".txt").read_text().split()
    where = {n: i for i, n in enumerate(names)}
    data = np.load(features, mmap_mode="r")
    for r in rows:
        r["key"] = state(r)
        r["f"] = data[where[r["file"]]].astype(np.float32)      # already unit length
    return rows


def reference(rows, before, after):
    """The last `before` picture and the first `after` picture that follows it.

    Only pictures with no hand anywhere in view may be a reference, as in the app.
    Live pictures are scored with or without a hand at the edge.
    """
    rows = [r for r in rows if r["hand_in_view"] == "0"]
    for i in range(len(rows) - 1, -1, -1):
        if rows[i]["key"] == before:
            nxt = next((r for r in rows[i + 1:] if r["key"] == after), None)
            if nxt is not None:
                return rows[i]["f"], nxt["f"]
    return None


def inside(peak, box, grow=1):
    """Is the patch within the part's box, grown by a patch? 180 px map to 32 patches."""
    if peak is None:
        return False
    k = 32 / 180
    y, x = peak
    return (box[0] * k - 1 - grow <= x <= box[2] * k + grow
            and box[1] * k - 1 - grow <= y <= box[3] * k + grow)


def auc(pos, neg):
    """Chance that a missing part scores lower than a fitted one."""
    a, b = np.array(pos)[:, None], np.array(neg)[None]
    return float(((a < b) + 0.5 * (a == b)).mean())


def main():
    rows, out = load(sys.argv[1]), Path(sys.argv[2])
    people = {int(p) for p in sys.argv[3:]} or set(range(1, 9))
    rows = [r for r in rows if int(r["person"]) in people]
    trials = defaultdict(list)
    for r in rows:
        trials[r["trial"]].append(r)
    result, table = {}, []
    for step, before, after, box in BIG:
        tally, scores, by_ref = defaultdict(Counter), defaultdict(list), {}
        hit = finds = 0
        size = []
        for trial, own in trials.items():
            pair = reference(own, before, after)
            if pair is None:
                continue
            area = step_area(*pair, ZONE)
            size.append(int(area.mask.sum()))
            mine = Counter()
            for r in rows:
                if r["person"] == own[0]["person"]:
                    continue
                kind = {before: "missing", after: "fitted"}.get(r["key"])
                if kind is None:
                    if (step, r["key"]) not in WRONG:
                        continue
                    kind = r["key"]
                verdict, score, peak = judge(r["f"], *pair, area)
                tally[kind][verdict] += 1
                scores[kind].append(score)
                if kind == "missing" and verdict in ("missing", "wrong"):
                    finds += 1
                    hit += inside(peak, box)
                if kind in ("missing", "fitted"):
                    mine[kind, "ok" if (verdict == "done") == (kind == "fitted")
                         and verdict != "cannot tell" else "not"] += 1
            by_ref[trial] = {k: round(mine[k, "ok"] / max(1, mine[k, "ok"] + mine[k, "not"]), 3)
                             for k in ("missing", "fitted")}
        m, f = tally["missing"], tally["fitted"]
        nm, nf = sum(m.values()), sum(f.values())
        result[step] = {
            "references": len(by_ref), "area_patches_median": float(np.median(size)),
            "missing_checks": nm, "found": (m["missing"] + m["wrong"]) / nm,
            "missed": m["done"] / nm, "fitted_checks": nf,
            "false_alarm": (f["missing"] + f["wrong"]) / nf,
            "cannot_tell": (m["cannot tell"] + f["cannot tell"]) / (nm + nf),
            "right_place": hit / max(1, finds), "auroc": auc(scores["missing"], scores["fitted"]),
            "verdicts": {k: dict(v) for k, v in tally.items()},
            "worst_reference": min(by_ref.items(), key=lambda t: min(t[1].values()))}
    for step, before, after, states in SMALL:
        tally, scores, refs, spots_seen = defaultdict(Counter), defaultdict(list), 0, []
        for trial, own in trials.items():
            pair = reference(own, before, after)
            if pair is None:
                continue
            refs += 1
            spots = []
            for spot in step_areas(*pair, ZONE):
                ys, xs = np.nonzero(spot.mask)
                c = (int(round(ys.mean())), int(round(xs.mean())))
                name = next((n for n, b in CORNERS.items() if inside(c, b)), None)
                if name:
                    spots.append((name, spot))
            spots_seen.append(len({n for n, _ in spots}))
            for r in rows:
                if (r["person"] == own[0]["person"] or r["state"] not in states
                        or r["small_parts_present"] == "?"):
                    continue
                for name, spot in spots:
                    kind = "fitted" if name in r["small_parts_present"].split() else "missing"
                    verdict, score, _ = judge(r["f"], *pair, spot)
                    tally[kind][verdict] += 1
                    scores[kind].append(score)
        m, f = tally["missing"], tally["fitted"]
        nm, nf = sum(m.values()), sum(f.values())
        result[step + " (small, no bar)"] = {
            "references": refs, "spots_found_of_4_mean": float(np.mean(spots_seen)),
            "missing_checks": nm, "found": (m["missing"] + m["wrong"]) / nm,
            "fitted_checks": nf, "false_alarm": (f["missing"] + f["wrong"]) / nf,
            "cannot_tell": (m["cannot tell"] + f["cannot tell"]) / (nm + nf),
            "auroc": auc(scores["missing"], scores["fitted"]),
            "verdicts": {k: dict(v) for k, v in tally.items()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'step':32s} {'refs':>4s} {'missing':>8s} {'found':>7s} {'fitted':>7s} "
          f"{'false':>7s} {'unsure':>7s} {'place':>6s} {'AUROC':>7s}")
    for k, v in result.items():
        print(f"{k:32s} {v['references']:4d} {v['missing_checks']:8d} {v['found']:7.1%} "
              f"{v['fitted_checks']:7d} {v['false_alarm']:7.1%} {v['cannot_tell']:7.1%} "
              f"{v.get('right_place', float('nan')):6.0%} {v['auroc']:7.4f}")
    for step, wrong in WRONG:
        print(f"{step} step, live picture shows '{wrong}':", result[step]["verdicts"].get(wrong))


if __name__ == "__main__":
    main()
