"""A8 extraction render audit (stages._extract): the disc footprint must equal P27.render's ellipse exactly, with zero tolerance.

Regression for the A8-HAM-extract failure of 2026-12-19 01:06. On 600 x 450 HAM images the audit footprint computed x * W / 224 while
P27.render computes x * (W / 224). The two round differently when an edge falls on an integer pixel boundary, which shifted the outline
by one row or column (373 'changed pixels outside the disc' in 13 of 600 audited renders).
"""
import inspect, sys
from pathlib import Path
import numpy as np, pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]; HERE = ROOT / "scripts/replication/extensions/a7_a8_pad"
sys.path[:0] = [str(HERE), str(ROOT / "scripts/replication/v11"), str(ROOT / "scripts/replication/p27_padufes")]
import stages as St
import evaluate as P27

GREY = 200


def _img(shape, seed=0):
    """Textured RGB image with no pure-black pixel, so every disc pixel is a change."""
    r = np.random.default_rng(seed); return r.integers(20, 255, size=(*shape, 3), dtype=np.uint8)


def _outside(a0, a1, xy):
    # the guard's expression in stages._extract, verbatim (asserted below)
    return int(((a0 != a1).any(2) & ~St.disc_footprint(a0.shape, xy)).sum())


def _old_footprint(shape, xy, d224=27):
    """The pre-fix arithmetic, kept only to show that the regression cases exercise the bug."""
    H, W = shape[:2]; x, y = xy; im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).ellipse([x * W / 224, y * H / 224, (x + d224) * W / 224 - 1, (y + d224) * H / 224 - 1], fill=255); return np.asarray(im) > 127


def _changed(shape, xy, seed=0):
    a0 = _img(shape, seed); a1 = P27.render(a0, xy); return a0, a1, (a0 != a1).any(2)


def test_guard_uses_this_expression_and_zero_tolerance():
    src = inspect.getsource(St._extract)
    assert '((a0 != a1).any(2) & ~disc_footprint(a0.shape, sp["place"][n][v])).sum()' in src
    assert 'assert bad == 0' in src
    assert P27.D224 == 27 == inspect.signature(St.disc_footprint).parameters["d224"].default


@pytest.mark.parametrize("x", [57, 84, 141, 168])
@pytest.mark.parametrize("y", [0, 40, 85, 112, 150, 197])
def test_ham_600x450_footprint_equals_render(x, y):
    a0, a1, ch = _changed((450, 600), (x, y))
    fp = St.disc_footprint(a0.shape, (x, y))
    assert (fp == ch).all(), (x, y, int((fp != ch).sum()))
    assert _outside(a0, a1, (x, y)) == 0


def test_ham_regression_cases_fail_with_the_old_arithmetic():
    """At x = 57, 84, 141, 168 an edge sits on an integer pixel boundary; the old footprint disagrees with the render there."""
    n_bad = 0
    for x in (57, 84, 141, 168):
        for y in (0, 40, 85, 112, 150, 197):
            a0, a1, ch = _changed((450, 600), (x, y)); n_bad += int((ch & ~_old_footprint(a0.shape, (x, y))).sum() > 0)
    assert n_bad > 0


def test_ham_full_grid_footprint_equals_render():
    shape = (450, 600); a0 = np.full((*shape, 3), GREY, np.uint8)
    for x in range(0, 198, 3):
        for y in range(0, 198, 3):
            ch = (a0 != P27.render(a0, (x, y))).any(2)
            assert (St.disc_footprint(shape, (x, y)) == ch).all(), (x, y)


def test_pad_512x512_geometry_unchanged():
    """PAD (512 x 512) passed the audit before the fix: the new footprint equals the render and the old one on the full grid."""
    shape = (512, 512); a0 = np.full((*shape, 3), GREY, np.uint8)
    for x in range(0, 198, 3):
        for y in range(0, 198, 3):
            ch = (a0 != P27.render(a0, (x, y))).any(2); fp = St.disc_footprint(shape, (x, y))
            assert (fp == ch).all(), (x, y)
            assert (fp == _old_footprint(shape, (x, y))).all(), (x, y)


@pytest.mark.parametrize("shape,xy", [((450, 600), (57, 85)), ((450, 600), (84, 112)), ((512, 512), (50, 153))])
def test_genuine_change_outside_the_footprint_still_fails(shape, xy):
    a0, a1, _ = _changed(shape, xy)
    assert _outside(a0, a1, xy) == 0
    fp = St.disc_footprint(a0.shape, xy); yy, xx = np.argwhere(~fp)[len(np.argwhere(~fp)) // 2]
    bad = a1.copy(); bad[yy, xx, 0] ^= 1                                   # one channel of one pixel, far from the disc
    assert _outside(a0, bad, xy) == 1
    edge = a1.copy(); ring = np.argwhere(~fp & np.pad(fp, 1)[2:, 1:-1])     # a pixel directly next to the outline
    edge[tuple(ring[0])] = (0, 0, 0)
    assert _outside(a0, edge, xy) == 1
