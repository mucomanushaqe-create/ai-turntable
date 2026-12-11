"""The bleed margin of LightEngine: the picture runs past the hole's rim. No window, fixed seeds."""

import copy
import warnings

import numpy as np

import common
from light_engine import LightEngine

STATE = dict(awake=1, awake_level=1.0, energy=0.9, tone=0.8, presence=1.0, phase=0.0, volume=0.7, sparkle=False, acrylic=False)
LAYERS = {"levels": [0.8, 0.7, 0.7, 0.7]}


def cfg_demo(**light):
    cfg = copy.deepcopy(common.load_config("demo"))
    cfg["light"].update(light)
    return cfg


def run(cfg, size, bleed=None, n=20, seed=3):
    engine = LightEngine(cfg, size, seed) if bleed is None else LightEngine(cfg, size, seed, bleed=bleed)
    return [engine.render(0.1, STATE, LAYERS) for _ in range(n)]


def radius(size):
    c = np.arange(size) + 0.5 - size / 2
    return np.hypot(*np.meshgrid(c, c))


def test_zero_bleed_is_the_old_picture():
    cfg = cfg_demo()
    assert all(np.array_equal(a, b) for a, b in zip(run(cfg, 96), run(cfg, 96, 0.0)))


def test_ring_is_lit_and_outside_is_black():
    size, bleed = 200, 0.1
    frame = run(cfg_demo(), size, bleed)[-1]
    r = radius(size)
    rim = size / 2 / (1 + bleed)
    ring = (r > rim + 2) & (r < size / 2 - 3)
    assert frame[ring].mean() > 20
    assert (frame[r > size / 2 + 1] == 0).all()


def engines(awake_level=1.0, n=20):
    """A plain engine on a 101 grid and a bleed engine on a 111 grid: both grids have a cell of 0.02 disc units, so
    the small grids coincide in the middle and the bleed engine's terms[:, 5:106, 5:106] are the plain engine's."""
    state = dict(STATE, awake_level=awake_level)
    plain, wide = LightEngine(cfg_demo(field_res=101), 96, 3), LightEngine(cfg_demo(field_res=111), 96, 3, bleed=0.1)
    for _ in range(n):
        plain.render(0.1, state, LAYERS)
        wide.render(0.1, state, LAYERS)
    return plain, wide


def hole_diff(plain, wide, shift=0):
    crop = wide.terms[:, 5 + shift:106 + shift, 5 + shift:106 + shift]
    return np.abs(crop - plain.terms)[:, plain.rho <= 1].max()


def test_composition_does_not_scale():
    """The masses' light, which is not blurred, is the same in the hole whatever the bleed. The picture itself
    (blurred, with the edge value standing in past the grid) is the same up to the blur at the plain grid's edge."""
    plain, wide = engines()
    diff = hole_diff(plain, wide)
    print(f"max difference of the masses' light in the hole: {diff:.3g}")
    assert diff < 1e-5
    assert hole_diff(plain, wide, shift=1) > 1e-3        # a crop one cell off does not match: the test can tell
    light = lambda e: e._field(e.time, e.energy, e.tone, np.ones(4), 1.0)[0]
    rgb = np.abs(light(wide)[:, 5:106, 5:106] - light(plain))
    inner, hole = plain.rho <= 0.5, plain.rho <= 1
    print(f"picture: max difference in the middle {rgb[:, inner].max():.3g}, in the whole hole {rgb[:, hole].max():.3g}")
    assert rgb[:, inner].max() < 1e-5
    assert rgb[:, hole].max() < 3e-2                     # measured 1.5e-2 of a peak light of about 1, at the rim (the flood runs on past it)


def test_wake_up_leaves_the_hole_alone_and_lights_the_ring_with_the_rim():
    for level in (0.6, 0.3):
        plain, wide = engines(level)
        diff = hole_diff(plain, wide)
        print(f"awake_level {level}: max difference in the hole: {diff:.3g}")
        assert diff < 1e-5
        assert plain.terms.max() > 0.1                   # something is lit, so the comparison means something
    plain, wide = engines(1.0)
    ring = (wide.rho > 1.02) & (wide.rho < 1.08)
    assert np.allclose(wide.reach[ring], 1.0)            # the front of the needle drop treats the ring as the rim
    light = lambda e: e._field(e.time, e.energy, e.tone, np.ones(4), 1.0)[0].mean(0)
    assert light(wide)[ring].mean() > 0.5 * light(plain)[plain.rho <= 1].mean()      # the picture runs on into the ring
    frame = LightEngine(cfg_demo(), 200, 3, bleed=0.1).render(0.1, dict(STATE, awake_level=1.0), LAYERS)
    r = radius(200)
    assert frame[(r > 200 / 2 / 1.1 + 2) & (r < 97)].mean() > 20


def test_odd_bleed_does_not_raise():
    cfg = cfg_demo()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for bleed in (50.0, -1.0, float("nan"), float("inf"), None, "x", True, 1e308, np.float32(0.1)):
            frame = LightEngine(cfg, 48, 1, bleed=bleed).render(0.1, STATE, LAYERS)
            assert frame.shape == (48, 48, 3)
    assert LightEngine(cfg, 48, 1, bleed=True).bleed == 0
    assert LightEngine(cfg, 48, 1, bleed=np.float32(0.1)).bleed == float(np.float32(0.1))
    assert LightEngine(cfg, 48, 1, bleed=1e308).bleed == 1.0
