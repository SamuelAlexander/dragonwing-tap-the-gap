"""Tap the Gap: learn a step from a single take, and show the missing part when somebody skips it.

Teaching: the first and the last still picture of the take differ in two places. The part was taken from the one and
put in the other. The app keeps those two places and a cut-out of the part, taken where it lay in the open.

Watching: the place where the part belongs is compared with the taught pictures from before and after the step. When
that place still looks like before, the part still lies where it was taken from, and hands are busy somewhere else for
`patience` seconds, the step was skipped: the part shows itself, see-through, on its way to its place. It goes when the
real part is in.

The app knows nothing about gears. It says "missing", "done" or "cannot tell", and nothing about wrong parts.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .check import judge, similarity, step_area, step_areas

BLOCK = 16                      # side of a block for the plain pixel comparison


def blocks(a, b):
    """Mean color difference per block of two pictures."""
    d = np.abs(cv2.GaussianBlur(a, (0, 0), 1.5).astype(np.float32) - cv2.GaussianBlur(b, (0, 0), 1.5)).max(2)
    h, w = d.shape
    return cv2.resize(d, (w // BLOCK, h // BLOCK), interpolation=cv2.INTER_AREA)


def still_ends(frames, moving=14.0):
    """(before, after): the middle of the still run at each end of the take, or simply its first and last picture."""
    move = np.array([blocks(a, b).max() for a, b in zip(frames, frames[1:])]) > moving
    if not move.any():
        raise ValueError("nothing happens in this take")
    first, last = int(move.argmax()), len(move) - int(move[::-1].argmax())
    return frames[first // 2], frames[(last + len(frames) - 1) // 2]


def last_like_before(frames, before, after, box):
    """Number of the last frame in which the middle of `box` looks more like `before` than like `after`."""
    x, y, s = box
    w = np.s_[int(y - s / 5):int(y + s / 5), int(x - s / 5):int(x + s / 5)]
    off = lambda f, g: np.abs(f[w].astype(np.float32) - g[w]).mean()
    return max(i for i, f in enumerate(frames) if off(f, before) < off(f, after))


def cut(picture, box, side=448):
    x, y, s = box
    k = side / s
    return cv2.warpAffine(picture, np.float32([[k, 0, side / 2 - x * k], [0, k, side / 2 - y * k]]), (side, side),
                          flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def cut_out(before, after, box, low=20):
    """Mask (0..1) of the part that left `box`, from the pixels that changed there."""
    a, b = (cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2LAB), (0, 0), 1.2).astype(np.float32) for i in (before, after))
    x, y, s = box
    window = np.zeros(before.shape[:2], np.uint8)
    cv2.rectangle(window, (int(x - s / 2), int(y - s / 2)), (int(x + s / 2), int(y + s / 2)), 1, -1)
    m = np.uint8((np.linalg.norm(a - b, axis=2) > low) & (window > 0)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise ValueError("no part found to cut out")
    m = np.uint8(labels == 1 + np.argmax(stats[1:, 4])) * 255
    outer, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = cv2.drawContours(np.zeros_like(m), outer, -1, 255, -1)
    return cv2.GaussianBlur(m, (0, 0), 1.0).astype(np.float32) / 255


def where_to(before, after, mask, box, top=0.6):
    """How far, in pixels, the cut-out part moved to its new place.

    On its place a part can be turned and half hidden, so only its upper `top` is compared, in color, and the spot must
    also be one where the picture changed. `top` was picked on two teaching takes of the same gearbox.
    """
    a, b = (cv2.cvtColor(cv2.GaussianBlur(i, (0, 0), 2.0), cv2.COLOR_BGR2LAB).astype(np.float32) for i in (before, after))
    changed = np.float32(np.linalg.norm(a - b, axis=2) > 14)
    ys, xs = np.nonzero(mask > 0.5)
    y0, x0, x1 = ys.min(), xs.min(), xs.max() + 1
    y1 = y0 + int((ys.max() + 1 - y0) * top)
    m = np.float32(mask[y0:y1, x0:x1] > 0.5)
    h, w = m.shape
    x, y, s = box
    left, up = max(0, int(x - s / 2 - w / 2)), max(0, int(y - s / 2 - h / 2))
    window = np.s_[up:int(y + s / 2 + h / 2), left:int(x + s / 2 + w / 2)]
    fit = cv2.matchTemplate(changed[window], m, cv2.TM_CCORR) / m.sum()
    for k in range(3):
        one = cv2.matchTemplate(b[window][..., k].copy(), a[y0:y1, x0:x1, k].copy(), cv2.TM_CCOEFF_NORMED, mask=m)
        fit += np.nan_to_num(one, nan=-1, posinf=-1, neginf=-1) / 3
    row, col = np.unravel_index(int(fit.argmax()), fit.shape)
    return left + col - x0, up + row - y0, float(fit.max() / 2)


@dataclass
class Place:
    box: tuple                  # middle x, middle y, side, in pixels
    before: np.ndarray
    after: np.ndarray
    area: object


class Gap:
    def __init__(self, take, features, patience=1.0, fps=24):
        self.features, self.patience, self.fps = features, patience, fps
        self.first, self.last = still_ends(take)
        h, w = self.first.shape[:2]
        a, b = features(self.first), features(self.last)
        self.change = 1.0 - similarity(a, b)    # what the app sees of the step: how much each patch changed
        spots = step_areas(a, b, keep=0.3)      # a part on its place can be half hidden
        if len(spots) < 2:
            raise ValueError("the take must move a part from one place to another")
        boxes = []
        for s in spots[:2]:
            ys, xs = np.nonzero(s.mask)
            n = s.mask.shape[0]
            size = max((np.ptp(xs) + 1) * w, (np.ptp(ys) + 1) * h) / n * 1.35
            boxes.append(((xs.mean() + .5) * w / n, (ys.mean() + .5) * h / n, max(size, w / 6)))
        # a part is picked up before it is put down: its old place is the first to stop looking like before
        left = [last_like_before(take, self.first, self.last, box) for box in boxes]
        order = (0, 1) if left[0] < left[1] else (1, 0)
        self.source, self.target = (self._place(boxes[i]) for i in order)
        self.mask = cut_out(self.first, self.last, self.source.box)
        self.shift = where_to(self.first, self.last, self.mask, self.target.box)
        self.reset()

    def _place(self, box):
        a, b = self.features(cut(self.first, box)), self.features(cut(self.last, box))
        return Place(box, a, b, step_area(a, b))

    def reset(self):
        self.bench, self.busy, self.alert, self.good, self.said = None, 0, None, 0, ("cannot tell", "cannot tell")

    def new_clip(self):
        """The camera was off for a while: take the bench as it is now, but keep an open alert."""
        self.bench, self.busy, self.good = None, 0, 0

    def judge(self, frame):
        """(verdict and score where the part belongs, the same where it was taken from)."""
        out = []
        for p in (self.target, self.source):
            verdict, score, _ = judge(self.features(cut(frame, p.box)), p.before, p.after, p.area)
            out.append((verdict, round(score, 3)))
        return out

    def elsewhere(self, frame):
        """Share of the picture that changed since this build began, away from the two taught places.

        A hand that reaches to one of them is one connected change with it, and does not count.
        """
        d = np.uint8(blocks(frame, self.bench) > 18)
        n, labels = cv2.connectedComponents(d, connectivity=8)
        near = set()
        for x, y, s in (self.source.box, self.target.box):
            near |= set(np.unique(labels[max(0, int((y - s / 2) // BLOCK)):int((y + s / 2) // BLOCK) + 1,
                                         max(0, int((x - s / 2) // BLOCK)):int((x + s / 2) // BLOCK) + 1]))
        return float((~np.isin(labels, list(near | {0}))).mean())

    def look(self, frame, i, every):
        """Judge frame number `i`; frames come `every` apart. Returns a line for the log."""
        if self.bench is None:
            self.bench = frame.copy()
        (there, score), (origin, lies) = self.judge(frame)
        moved = self.elsewhere(frame)
        self.said = there, origin
        skipping = there == "missing" and origin == "missing" and moved > 0.03
        self.busy = self.busy + every if skipping else 0
        if self.alert is None and self.busy >= self.patience * self.fps:
            self.alert = i
        self.good = self.good + 1 if there == "done" else 0
        if self.alert is not None and self.good >= 3:
            self.alert = None
        return {"frame": i, "place": there, "score": score, "origin": origin, "origin_score": lies,
                "moved": round(moved, 3), "ghost": self.alert is not None}

    def draw(self, frame, i):
        """The frame with the see-through part on its way. Untouched when nothing is missing, or when a hand is at the place."""
        if self.alert is None or self.said[0] != "missing":
            return frame
        t = (i - self.alert) / self.fps
        ease = lambda v: (lambda u: u * u * (3 - 2 * u))(min(1.0, max(0.0, v)))
        dx, dy, _ = self.shift
        go, up, down = ease((t - .15) / .85), ease(t / .5), ease((t - 1.0) / .45)
        height = 0.75 * self.source.box[2] * .5
        x, y = dx * go, dy * go - height * up * (1 - down)
        move = np.float32([[1, 0, x], [0, 1, y]])
        h, w = self.mask.shape
        part = cv2.warpAffine(self.first, move, (w, h)).astype(np.float32)
        m = cv2.warpAffine(self.mask, move, (w, h))
        # what moves in front of the bench also moves in front of the ghost
        front = np.abs(cv2.GaussianBlur(frame, (0, 0), 2).astype(np.float32) - cv2.GaussianBlur(self.bench, (0, 0), 2)).max(2)
        front = cv2.GaussianBlur(np.float32(front > 26), (0, 0), 2)
        m = m * (1 - np.clip(front * 1.5, 0, 1)) * ease(t / .3)
        breathe = .72 - .2 * ease((t - 1.6) / .4) * (.5 - .5 * np.cos((t - 1.6) * 4.2))     # waiting on its place, it pulses gently
        k = (m * breathe)[..., None]
        out = frame * (1 - k) + (part * .88 + 255 * .12) * k
        rim = np.clip(cv2.dilate(m, np.ones((3, 3))) - m, 0, 1)[..., None] * .85
        return np.uint8(np.clip(out * (1 - rim) + np.float32([238, 244, 242]) * rim, 0, 255))
