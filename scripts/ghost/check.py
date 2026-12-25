"""Is this step done? Compare a hands-free view with the bench before and after the step.

The teaching take gives two pictures for every step: `before` and `after`. Where they
differ is the step's own area. In that area a live view should look like `after`. If it
looks like `before`, the part is missing. If it looks like neither, it is the wrong part,
the wrong way round, or something is in the way.

Comparing with both pictures matters: a change of light lowers both similarities by
about the same amount, so their difference moves much less than either of them.
"""

from dataclasses import dataclass

import cv2
import numpy as np


def local_similarity(a, b, radius=1):
    """For each patch of a, the best cosine similarity to b within `radius` patches."""
    rows, cols, _ = a.shape
    best = np.full((rows, cols), -1.0, np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y0, y1 = max(0, -dy), min(rows, rows - dy)
            x0, x1 = max(0, -dx), min(cols, cols - dx)
            sim = np.einsum("ijk,ijk->ij", a[y0:y1, x0:x1], b[y0 + dy:y1 + dy, x0 + dx:x1 + dx])
            best[y0:y1, x0:x1] = np.maximum(best[y0:y1, x0:x1], sim)
    return best


def similarity(a, b, radius=1):
    """Both directions, so a thing that appeared counts as much as a thing that vanished."""
    return np.minimum(local_similarity(a, b, radius), local_similarity(b, a, radius))


@dataclass
class StepArea:
    mask: np.ndarray        # patches that belong to this step
    contrast: float         # how different before and after are there, 0 to 2


def step_areas(before, after, zone=None, floor=0.10, keep=0.5):
    """The separate spots a step changed, strongest first.

    `zone` is a mask of the build area, drawn once at setup, so that a hand resting on
    the mat is not taken for a part. The change map is smoothed a little, because single
    patches of a plain surface can differ a lot for no visible reason. A patch belongs to
    a spot if it changed by at least `keep` of the strongest change and by more than
    `floor`. Four nuts give four spots, so each gets its own verdict.
    """
    change = 1.0 - similarity(before, after)
    if zone is not None:
        change = np.where(zone, change, 0.0).astype(np.float32)
    change = cv2.GaussianBlur(change, (3, 3), 0.7)
    mask = change >= max(floor, keep * float(change.max()))
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    spots = [labels == i for i in range(1, n)]
    spots.sort(key=lambda m: -change[m].sum())
    return [StepArea(m, float(change[m].mean())) for m in spots]


def step_area(before, after, zone=None, floor=0.10, keep=0.5):
    """The single strongest spot; an empty mask when nothing changed."""
    spots = step_areas(before, after, zone, floor, keep)
    return spots[0] if spots else StepArea(np.zeros(before.shape[:2], bool), 0.0)


def judge(live, before, after, area, unsure=0.2, odd=0.7, unlike=1.0, small=40):
    """('done' | 'missing' | 'wrong' | 'cannot tell', score, peak patch).

    The score is in units of the step's own contrast, because a nut changes the picture
    less than a tube does: about +1 looks like `after`, about -1 looks like `before`.
    `wrong` means further from both pictures than `unlike` times their own difference.
    From `odd` to `unlike` the answer is `cannot tell`: a wrong part, or a new reflection on
    the right one. Areas under `small` patches are too noisy for that middle band.
    """
    if not area.mask.any():
        return "cannot tell", 0.0, None
    # only the step's area and its neighbors matter: same numbers, a fraction of the work
    ys, xs = np.nonzero(area.mask)
    top, left = max(0, ys.min() - 1), max(0, xs.min() - 1)
    window = np.s_[top:ys.max() + 2, left:xs.max() + 2]
    mask = area.mask[window]
    to_after = similarity(live[window], after[window])
    to_before = similarity(live[window], before[window])
    like_after = float(to_after[mask].mean())
    like_before = float(to_before[mask].mean())
    score = (like_after - like_before) / area.contrast
    # smoothed inside the mask, so that a lone odd patch does not place the circle
    weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    lack = cv2.GaussianBlur(np.where(mask, 1.0 - to_after, 0.0).astype(np.float32), (0, 0), 1.0)
    lack = np.where(mask, lack / np.maximum(weight, 1e-6), -1.0)
    y, x = np.unravel_index(int(lack.argmax()), lack.shape)
    peak = (int(y + top), int(x + left))
    distance = (1.0 - max(like_after, like_before)) / area.contrast
    if distance > unlike:
        return "wrong", score, peak
    if distance > odd and area.mask.sum() >= small:
        return "cannot tell", score, peak
    if abs(score) < unsure:
        return "cannot tell", score, peak
    return ("done" if score > 0 else "missing"), score, peak
