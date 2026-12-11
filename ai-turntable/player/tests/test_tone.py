"""Tone in the music and light engines: no sound card, no window, fixed seeds."""

import copy

import numpy as np
from scipy import signal

import common
from light_engine import LightEngine
from music_engine import MusicEngine

HF_ABS, HF_HZ = 1e-3, 8000.0     # no sample of the >8 kHz band above -60 dBFS (the limit test_accept uses)
D2_FACTOR, D2_WINDOW_S, D2_FLOOR = 10.0, 0.04, 1e-5   # click: |second difference| > 10 x its local RMS (+-40 ms)

SMALL = 96
BASE = dict(awake=1, awake_level=1.0, energy=0.6, presence=1.0, phase=0.2, volume=0.7, sparkle=False, acrylic=False)


def inside_mask(size):
    """Pixels whose centre is within the inscribed circle (radius size/2, centred)."""
    c = (size - 1) / 2
    y, x = np.mgrid[0:size, 0:size]
    return (x - c) ** 2 + (y - c) ** 2 <= (size / 2) ** 2


def clicks(x, sr):
    """(samples whose second difference is a click, peak of the >8 kHz band): the click test of test_accept, compact."""
    x = x.astype(np.float64)
    dd, half = np.diff(x, 2), int(D2_WINDOW_S * sr)
    c = np.concatenate([[0.0], np.cumsum(dd ** 2)])
    i = np.arange(len(dd))
    lo, hi = np.maximum(i - half, 0), np.minimum(i + half + 1, len(dd))
    local = np.sqrt((c[hi] - c[lo]) / (hi - lo))
    over = int((np.abs(dd) / np.maximum(local, D2_FLOOR) > D2_FACTOR).sum())
    hf = signal.sosfilt(signal.butter(4, HF_HZ, "highpass", fs=sr, output="sos"), x)
    return over, float(np.abs(hf).max())


def cfg_demo():
    return copy.deepcopy(common.load_config("demo"))


# ---------------------------------------------------------------- music

def mean_chord_tone(tone, seed=7, changes=600):
    cfg = cfg_demo()
    m = MusicEngine(cfg, seed)
    table = m.st["chord_tone"]
    picked = []
    for i in range(changes):
        m._change_chord(i, 0.0, tone)
        picked.append(table[m.chord])
    return float(np.mean(picked))


def test_chord_choice_follows_tone():
    lo, hi = mean_chord_tone(0.0), mean_chord_tone(1.0)
    assert hi > lo + 0.2                      # asserted margin: 0.2 of the 0..1 chord_tone range
    assert mean_chord_tone(1.0) == hi         # deterministic for a seed


def chord_run(width, tone, seed=1, changes=60):
    m = MusicEngine(cfg_demo(), seed)
    m.m["chord_tone_width"] = width
    seq = []
    for i in range(changes):
        before = m.chord
        m._change_chord(i, 0.0, tone)
        seq.append((before, m.chord))
    return seq, len(m.chords)


def test_chord_choice_survives_a_zero_weight():
    # a tiny width: every candidate is so far from the tone that all weights underflow to 0
    seq, count = chord_run(1e-3, 0.5)
    assert seq == chord_run(1e-3, 0.5)[0]                        # still deterministic for a seed
    assert all(0 <= new < count and new != old for old, new in seq)       # always a valid, different chord
    assert len({new for _, new in seq}) > 1                      # the equal-weights fallback does not get stuck


def render(tone_at, seconds, seed=3, **over):
    """Render `seconds` of audio; tone_at(t) gives the state's tone at each block."""
    cfg = cfg_demo()
    sr, block = cfg["audio"]["sample_rate"], cfg["audio"]["block"]
    m = MusicEngine(cfg, seed)
    out = [m.render(block, {**BASE, **over, "tone": tone_at(b * block / sr)}) for b in range(int(seconds * sr / block))]
    return np.concatenate(out), cfg


def centroid(x, sr):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float((spec * np.fft.rfftfreq(len(x), 1 / sr)).sum() / spec.sum())


def test_brightness_rises_with_tone():
    sr = cfg_demo()["audio"]["sample_rate"]
    # 12 s is before the first chord change, so only the brightness differs
    dark, _ = render(lambda t: 0.0, 12)
    bright, _ = render(lambda t: 1.0, 12)
    c_dark, c_bright = centroid(dark[-6 * sr:], sr), centroid(bright[-6 * sr:], sr)
    assert c_bright > c_dark * 1.02


def test_tone_sweep_is_clean():
    # a 40 s sweep 0 -> 1 -> 0 crosses chord changes too, with sparkle on
    x, cfg = render(lambda t: 1 - abs(1 - t / 20), 40, sparkle=True)
    assert np.isfinite(x).all() and np.abs(x).max() <= 1.0
    over, hf_peak = clicks(x, cfg["audio"]["sample_rate"])
    assert over == 0 and hf_peak <= HF_ABS


# ---------------------------------------------------------------- light

def frames(tone, n=40, **state):
    cfg = cfg_demo()
    light = LightEngine(cfg, SMALL, 5)
    s = {**BASE, "energy": 0.8, **state}
    if tone is not None:
        s["tone"] = tone
    return [light.render(0.1, s, {}) for _ in range(n)]


def test_tone_half_is_the_default():
    a, b = frames(0.5), frames(None)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert LightEngine(cfg_demo(), SMALL, 5).p["default_tone"] == 0.5


def test_tone_sets_the_brightness_and_the_colours():
    mask = inside_mask(SMALL)
    low = frames(0.0)[-1][mask].astype(float)
    high = frames(1.0)[-1][mask].astype(float)
    luma = lambda px: (px @ [0.2126, 0.7152, 0.0722]).mean()      # Rec.709 weights
    assert luma(high) > 2.0 * luma(low)                           # asserted margin: 2x (measured about 3.5x)
    warm = lambda px: px[:, 0].mean() / px[:, 2].mean()           # a bright state is orange (明快 and 安宁 hold the share), a dark one blue and crimson
    assert warm(high) > warm(low)


# ---------------------------------------------------------------- block size, junk

def timeline(block, seconds=70, step=4096, seed=3):
    """The same state timeline cut into `block`-sized blocks. The tone flips between 0 and 1 on a multiple of `step` samples
    (a multiple of every block size used), across several chord changes; sparkle off, needle down."""
    cfg = cfg_demo()
    m = MusicEngine(cfg, seed)
    out = []
    for g in range(0, int(seconds * cfg["audio"]["sample_rate"]) // step * step, block):
        tone = float((g // (94 * step)) % 2)           # 0, then 1, then 0 ... every ~8 s, so the chord changes see different tones
        out.append(m.render(block, {**BASE, "tone": tone}))
    return np.concatenate(out), m


def test_tone_changes_do_not_depend_on_block_size():
    a, ma = timeline(1024)
    b, mb = timeline(2048)
    assert len(a) == len(b) and ma.chord == mb.chord
    assert np.abs(a - b).max() < 1e-4


JUNK = [float("nan"), float("inf"), float("-inf"), None, "bright", 10 ** 400]


def test_junk_tone_behaves_like_the_default_in_music():
    def run(state):
        m = MusicEngine(cfg_demo(), 2)
        return np.concatenate([m.render(1024, {**BASE, **state}) for _ in range(20)])
    base = run({})
    for junk in JUNK:
        assert np.array_equal(run({"tone": junk}), base), junk


def test_junk_tone_behaves_like_the_default_in_light():
    def run(state):
        light = LightEngine(cfg_demo(), SMALL, 5)
        return [light.render(0.1, {**BASE, "energy": 0.8, **state}, {}) for _ in range(10)]
    base = run({})
    for junk in JUNK:                                  # the key is present with a junk value, None included
        assert all(np.array_equal(x, y) for x, y in zip(run({"tone": junk}), base)), junk
