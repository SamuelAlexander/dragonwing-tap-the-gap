import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ghost.check import judge, similarity, step_area  # noqa: E402

rng = np.random.default_rng(0)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def bench(part=None, noise=0.0):
    """A 16 x 16 field of random features; `part` overwrites a 4 x 4 block."""
    f = np.random.default_rng(1).normal(size=(16, 16, 64)).astype(np.float32)
    if part is not None:
        f[5:9, 6:10] = np.random.default_rng(part).normal(size=(4, 4, 64))
    return unit(f + noise * rng.normal(size=f.shape)).astype(np.float32)


BEFORE, AFTER = bench(), bench(part=7)
AREA = step_area(BEFORE, AFTER)


def test_area_is_the_part():
    want = np.zeros((16, 16), bool)
    want[5:9, 6:10] = True
    assert (AREA.mask == want).all()


def test_verdicts():
    assert judge(bench(part=7, noise=0.3), BEFORE, AFTER, AREA)[0] == "done"
    assert judge(bench(noise=0.3), BEFORE, AFTER, AREA)[0] == "missing"
    assert judge(bench(part=8, noise=0.3), BEFORE, AFTER, AREA)[0] == "wrong"


def test_missing_points_at_the_part():
    y, x = judge(bench(noise=0.3), BEFORE, AFTER, AREA)[2]
    assert 5 <= y < 9 and 6 <= x < 10


def test_same_view_is_identical():
    assert np.allclose(similarity(AFTER, AFTER), 1.0, atol=1e-5)


def test_no_change_cannot_tell():
    assert judge(BEFORE, BEFORE, BEFORE, step_area(BEFORE, BEFORE))[0] == "cannot tell"


def test_window_gives_the_same_score_as_the_whole_picture():
    live = bench(part=7, noise=0.5)
    whole = (similarity(live, AFTER)[AREA.mask].mean() - similarity(live, BEFORE)[AREA.mask].mean()) / AREA.contrast
    assert np.isclose(judge(live, BEFORE, AFTER, AREA)[1], whole, atol=1e-6)
