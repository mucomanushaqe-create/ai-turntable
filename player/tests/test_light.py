"""The light engine on its own: night, needle drop, sparks, determinism and junk inputs. No window, fixed seeds."""

import copy
import math
from pathlib import Path

import numpy as np

import common
from light_engine import LightEngine

SIZE = 96
STATE = dict(awake=1, awake_level=1.0, energy=0.5, tone=0.5, phase=0.0, volume=0.7, sparkle=False, acrylic=False)
LAYERS = dict(levels=[0.8, 0.7, 0.6, 0.5], tint=0.5, spark_seq=0, spark_amp=0.0, spark_pos=0.0)
JUNK = [float("nan"), float("inf"), float("-inf"), None, "bright", "0.9", True, 10 ** 400, [1], {"a": 1}]


def cfg_demo():
    return copy.deepcopy(common.load_config("demo"))


def inside_mask(size):
    """Pixels whose centre is within the inscribed circle (radius size/2, centred)."""
    c = (size - 1) / 2
    y, x = np.mgrid[0:size, 0:size]
    return (x - c) ** 2 + (y - c) ** 2 <= (size / 2) ** 2


def run(state=None, layers=LAYERS, n=20, dt=0.1, seed=5, size=SIZE):
    light = LightEngine(cfg_demo(), size, seed)
    return [light.render(dt, {**STATE, **(state or {})}, layers) for _ in range(n)]


def test_outside_the_circle_is_black_and_the_picture_is_not():
    frame = run()[-1]
    mask = inside_mask(SIZE)
    assert frame.shape == (SIZE, SIZE, 3) and frame.dtype == np.uint8
    assert not frame[~mask].any()
    assert frame[mask].mean() > 10


def test_needle_up_is_black_and_the_drop_reveals_outward():
    assert not any(f.any() for f in run({"awake_level": 0.0}))
    light = LightEngine(cfg_demo(), SIZE, 5)
    for _ in range(5):
        frame = light.render(0.1, {**STATE, "awake_level": 0.2, "energy": 0.9}, LAYERS)
    c = np.arange(SIZE) + 0.5 - SIZE / 2
    r = np.hypot(*np.meshgrid(c, c)) / (SIZE / 2)
    assert frame[r < 0.3].mean() > 10               # the middle is lit ...
    assert not frame[r > 0.85].any()                # ... and the front has not reached the rim


def test_night_is_smaller_and_dimmer():
    mask = inside_mask(SIZE)
    for a, v in ((0.5, 0.5), (0.35, 0.62), (0.9, 0.9)):
        day = run({"energy": a, "tone": v, "phase": 0.0}, n=40)[-1]
        night = run({"energy": a, "tone": v, "phase": 1.0}, n=40)[-1]
        lit = lambda f: (f.mean(2) > 8)[mask].mean()
        assert night[mask].mean() < 0.6 * day[mask].mean(), (a, v)
        assert lit(night) < lit(day), (a, v)
    # the day does not start to fade before night_from
    early = run({"phase": 0.4}, n=40)[-1]
    assert np.array_equal(early, run({"phase": 0.0}, n=40)[-1])


def test_a_spark_brightens_a_patch_and_darkens_nothing():
    light = LightEngine(cfg_demo(), SIZE, 5)
    for _ in range(10):
        light.render(0.1, STATE, LAYERS)
    spark = dict(LAYERS, spark_seq=1, spark_amp=1.0, spark_pos=0.3)
    for _ in range(3):                                       # 0.3 s after the spark, near its peak
        frame = light.render(0.1, STATE, spark)
    ref = LightEngine(cfg_demo(), SIZE, 5)
    for _ in range(13):
        still = ref.render(0.1, STATE, LAYERS)
    diff = frame.astype(int) - still.astype(int)
    assert diff.min() >= 0 and diff.max() >= 10                    # brighter somewhere, nowhere darker
    assert (diff.max(2) > 0).mean() < 0.5                          # a patch, not the whole picture


def test_same_seed_same_frames_and_seeds_differ():
    a, b = run(seed=2), run(seed=2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[-1], run(seed=3)[-1])


def test_the_field_is_float32_end_to_end():
    light = LightEngine(cfg_demo(), SIZE, 0)
    for a, v, dusk in ((0.5, 0.5, 1.0), (0.95, 0.9, 1.0), (0.2, 0.15, 0.3)):
        rgb, terms = light._field(light.time, a, v, np.ones(4), dusk)
        assert rgb.dtype == np.float32 and terms.dtype == np.float32


def test_seed_zero_is_the_reference_composition(monkeypatch):
    # The engine's field matches the prototype blobs_look_six.field: seven states, three moments.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "out" / "blobs"))
    import blobs_look_five as five
    import blobs_look_six as six
    cfg = cfg_demo()
    cfg["light"]["field_res"] = 128
    engine = LightEngine(cfg, 808, 0, bleed=24 / 380)
    worst = 0.0
    for _, _, a, v in five.STATES:
        for moment in (0.0, 7.3, 31.0):
            t = five.SHEET_T + moment
            mine, _ = engine._field(t, a, v, np.ones(4), 1.0)
            worst = max(worst, float(np.abs(mine.transpose(1, 2, 0) - six.field(t, a, v)).max()))
    assert worst < 1e-4


def test_junk_state_behaves_like_a_missing_field():
    cfg = cfg_demo()
    for key in ("energy", "tone", "phase", "awake_level"):
        state = {k: v for k, v in STATE.items() if k != key}
        for junk in JUNK:
            missing, odd = LightEngine(cfg, SIZE, 5), LightEngine(cfg, SIZE, 5)
            for _ in range(5):
                x = missing.render(0.1, state, LAYERS)
                y = odd.render(0.1, {**state, key: junk}, LAYERS)
            assert np.array_equal(x, y), (key, junk)


def test_junk_layers_and_dt_do_not_raise_and_count_as_the_default_level():
    cfg = cfg_demo()
    default = cfg["light"]["default_level"]

    def last(layers):
        light = LightEngine(cfg, SIZE, 5)
        for _ in range(5):
            frame = light.render(0.1, STATE, layers)
        return frame

    base = last(dict(levels=[default] * 4))
    assert np.array_equal(last(None), base)
    assert np.array_equal(last({}), base)
    assert np.array_equal(last(dict(levels=[default, None, "x", float("nan")])), base)
    assert np.array_equal(last(dict(levels=[default, default])), base)         # too short: the rest is the default
    assert np.array_equal(last(dict(levels=None)), base)
    for junk in JUNK + [5, [10 ** 400] * 4, "levels"]:
        last(junk)                                              # layers that are not even a dict
        last(dict(levels=junk, spark_seq=junk, spark_amp=junk, spark_pos=junk, tint=junk))
    light = LightEngine(cfg, SIZE, 5)
    for dt in (float("nan"), -1.0, float("inf"), None, "x", 0.0, 10 ** 400):
        assert light.render(dt, STATE, LAYERS).shape == (SIZE, SIZE, 3)
    for state in (None, "x", 5, [], {}):
        assert light.render(0.1, state, LAYERS).shape == (SIZE, SIZE, 3)
    spark = LightEngine(cfg, SIZE, 5)
    for seq in (0, 1, 10 ** 30, float("nan"), float("inf"), -3, 2 ** 62):
        spark.render(0.1, STATE, dict(LAYERS, spark_seq=seq, spark_amp=1.0, spark_pos=0.5))


def test_the_clock_is_dt_alone():
    # one step of 1 s and ten steps of 0.1 s move the morph time the same distance
    one, ten = LightEngine(cfg_demo(), 32, 1), LightEngine(cfg_demo(), 32, 1)
    one.render(1.0, STATE, None)
    for _ in range(10):
        ten.render(0.1, STATE, None)
    assert math.isclose(one.time, ten.time, rel_tol=1e-9)
    assert one.time > cfg_demo()["styles"]["mist"]["light"]["start_time"]
