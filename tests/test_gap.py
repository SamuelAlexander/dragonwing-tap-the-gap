"""The skip rule and the cut-out, on drawn pictures with a stand-in for the network."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ghost.gap import Gap, still_ends  # noqa: E402

TRAY, PIN = (900, 300), (500, 420)


def fake(picture):
    """Color of each patch, spread over a few directions: enough to tell a part from the bench."""
    p = cv2.resize(picture, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) - 90
    f = np.dstack([p, np.full((32, 32), 25, np.float32)])
    return f / np.linalg.norm(f, axis=2, keepdims=True)


def bench(part=None, hand=None):
    im = np.full((720, 1280, 3), 90, np.uint8)
    if part:
        cv2.circle(im, part, 60, (40, 170, 230), -1)
        cv2.circle(im, part, 22, (200, 60, 40), -1)
    if hand:
        cv2.circle(im, hand, 90, (200, 120, 30), -1)
    return im


@pytest.fixture
def gap():
    take = [bench(TRAY)] * 6 + [bench(TRAY, TRAY)] * 4 + [bench(None, (700, 300))] * 6 + [bench(PIN, PIN)] * 4 + [bench(PIN)] * 6
    return Gap(take, fake)


def watch(gap, frames, every=3):
    return [gap.look(f, i * every, every) for i, f in enumerate(frames)]


def test_teaching_finds_both_places_and_the_way(gap):
    assert abs(gap.source.box[0] - TRAY[0]) < 40 and abs(gap.target.box[0] - PIN[0]) < 40
    assert abs(gap.shift[0] + 400) <= 3 and abs(gap.shift[1] - 120) <= 3


def test_skip_is_shown_only_after_a_second(gap):
    log = watch(gap, [bench(TRAY)] * 3 + [bench(TRAY, (120, 600))] * 12)
    assert [x["ghost"] for x in log].index(True) == 3 + 7        # 8 looks of 3 frames = 1 s
    assert (gap.draw(bench(TRAY, (120, 600)), 200) != bench(TRAY, (120, 600))).any()


def test_no_ghost_while_the_hand_is_at_the_part(gap):
    assert not any(x["ghost"] for x in watch(gap, [bench(TRAY)] * 3 + [bench(TRAY, (1010, 220))] * 20))


def test_no_ghost_when_nobody_is_there_or_the_part_is_in(gap):
    assert not any(x["ghost"] for x in watch(gap, [bench(TRAY)] * 30))
    gap.reset()
    assert not any(x["ghost"] for x in watch(gap, [bench(PIN)] * 3 + [bench(PIN, (120, 600))] * 20))


def test_ghost_goes_when_the_part_is_in(gap):
    log = watch(gap, [bench(TRAY)] * 2 + [bench(TRAY, (120, 600))] * 12 + [bench(PIN)] * 6)
    assert log[13]["ghost"] and not log[-1]["ghost"]


def test_a_take_without_movement_is_refused():
    with pytest.raises(ValueError):
        still_ends([bench(TRAY)] * 10)


def test_an_open_alert_lives_on_in_the_next_clip(gap):
    watch(gap, [bench(TRAY)] * 3 + [bench(TRAY, (120, 600))] * 12)
    gap.new_clip()
    assert gap.look(bench(TRAY), 100, 3)["ghost"]
    assert not watch(gap, [bench(PIN)] * 4)[-1]["ghost"]


def test_the_see_through_part_steps_aside_for_a_hand(gap):
    watch(gap, [bench(TRAY)] * 3 + [bench(TRAY, (120, 600))] * 12)
    frame = bench(TRAY)
    assert (gap.draw(frame, 200) != frame).any()
    gap.said = ("cannot tell", "missing")
    assert (gap.draw(frame, 200) == frame).all()
