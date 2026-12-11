"""cppn engine: all three numbers move the network, output shapes, determinism."""
import numpy as np

import common
import cppn_engine as c


def test_every_axis_changes_the_mixes():
    o = c.make_object(1)
    base = c.mixes((0, 0, 0), o)
    for axis in range(3):
        e = [0, 0, 0]; e[axis] = 0.9
        assert np.abs(c.mixes(e, o) - base).max() > 0.05, f"axis {axis} does not move the mixes"


def test_table_columns_are_measured_and_bounded():
    assert c.TABLE.shape == (8, 3) and np.all(np.abs(c.TABLE) <= 0.8)


def test_picture_is_round_and_deterministic():
    o = c.make_object(3)
    a = c.picture((.2, -.3, .4), o, n=48); b = c.picture((.2, -.3, .4), o, n=48)
    assert a.shape == (48, 48, 3) and a.dtype == np.uint8 and np.array_equal(a, b)
    assert a[0, 0].sum() == 0                          # corner is outside the circle


def test_sound_is_bounded_and_uses_the_team_chords():
    cfg = common.load_config("demo")["styles"]["mist"]["music"]
    x, chord = c.sound((.8, .2, 0), c.make_object(1), cfg, seconds=1.0, heart_bpm=70)
    assert x.dtype == np.float32 and np.abs(x).max() <= 1 and 0 <= chord < len(cfg["chords"])
    assert cfg["chord_tone"][chord] == max(cfg["chord_tone"])      # P near +1 picks the brightest chord
