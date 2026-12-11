"""Automatic acceptance criteria, offline (software plan section 9; the report format is section 10).

Every test states its exact definition in its docstring, asserts it, and writes what it measured
to out/accept/offline.json (one entry per criterion) so a report can quote the numbers.
Nothing here changes the engines or the config; a failing criterion stays failing.
"""

import copy
import json
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import ndimage, signal

import common
import render
from light_engine import M1, M2, LightEngine, _oklab, _srgb_to_linear
from music_engine import MusicEngine

ACCEPT_JSON = common.ROOT / "out" / "accept" / "offline.json"
SMALL, SLOW_FPS = 96, 10          # frame size and rate used where the picture's meaning does not need more


def cfg_demo():
    return copy.deepcopy(common.load_config("demo"))


def plain(x):
    """JSON-able copy of a measured value."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def record(name, passed, **measured):
    ACCEPT_JSON.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(ACCEPT_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data[name] = {"name": name, "pass": bool(passed), "measured": plain(measured)}
    ACCEPT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def inside_mask(size):
    """Pixels whose centre is within the inscribed circle (radius size/2, centred)."""
    c = (size - 1) / 2
    y, x = np.mgrid[0:size, 0:size]
    return (x - c) ** 2 + (y - c) ** 2 <= (size / 2) ** 2


def timetable(duration, rows, seed=1, mode="demo"):
    return {"mode": mode, "duration": duration, "seed": seed, "at": sorted(rows, key=lambda r: r["t"])}


# ---------------------------------------------------------------- shared long runs

STRESS = timetable(70.0, [
    dict(t=0, awake=1, room=0.5, phase=0.2, volume=0.7, sparkle=False, acrylic=False),
    dict(t=10, room=1.0), dict(t=12, room=0.0), dict(t=14, room=1.0), dict(t=15, room=0.0),
    dict(t=17, volume=1.0), dict(t=19, volume=0.0), dict(t=21, volume=0.7), dict(t=22, volume=1.0),
    dict(t=24, sparkle=True), dict(t=26, phase=1.0), dict(t=28, phase=0.0), dict(t=30, phase=1.0),
    dict(t=32, awake=0), dict(t=34, awake=1), dict(t=36, awake=0), dict(t=36.5, awake=1),
    dict(t=40, sparkle=False), dict(t=41, sparkle=True), dict(t=42, sparkle=False),
    dict(t=45, room=0.0, phase=0.9), dict(t=50, room=1.0, volume=1.0, phase=0.0, sparkle=True),
    dict(t=55, volume=0.2), dict(t=56, volume=1.0), dict(t=58, room=0.0), dict(t=60, room=1.0),
    dict(t=62, awake=0), dict(t=63, awake=1), dict(t=64, awake=0),
])


def run_with_frame_stats(tt):
    """Simulate with small frames; returns (Result, per-frame list of (t, awake_level, max pixel))."""
    stats = []
    res = render.drain(render.simulate(tt, cfg_demo(), size=SMALL, fps=SLOW_FPS),
                       lambda f: stats.append((f.t, f.state["awake_level"], int(f.rgb.max()))))
    return res, stats


@pytest.fixture(scope="session", autouse=True)
def fresh_json():
    """Start every test session with an empty offline.json, so no entry outlives its test."""
    ACCEPT_JSON.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def morning_run():
    return run_with_frame_stats(render.load_timetable(common.ROOT / "timetables" / "morning.toml"))


@pytest.fixture(scope="module")
def stress_run():
    return run_with_frame_stats(STRESS)


# ---------------------------------------------------------------- reaction time

JUMP, AFTER, SEEDS = 60.0, 100.0, range(8)
BIN_S = 0.5                          # loudness bins
PLATEAU = (10.0, 20.0)               # end level: mean over 10-20 s after the jump


def crossing(t, y, t_jump, end=PLATEAU):
    """Seconds after t_jump at which y first reaches before + 0.9 * (end - before), linearly
    interpolated between the two samples around the crossing. before = mean of y over the 10 s up to
    and including t_jump; end = mean over `end` seconds after the jump (or over the last 10 s of the
    run if end is None). Returns (time, before, end)."""
    y0 = y[(t > t_jump - 10) & (t <= t_jump)].mean()
    y1 = y[t > t[-1] - 10].mean() if end is None else y[(t > t_jump + end[0]) & (t <= t_jump + end[1])].mean()
    goal = y0 + 0.9 * (y1 - y0)
    for k in np.where(t > t_jump)[0]:
        if y[k] >= goal:
            return float(t[k - 1] + (t[k] - t[k - 1]) * (goal - y[k - 1]) / (y[k] - y[k - 1]) - t_jump), y0, y1
    return math.inf, y0, y1


def test_reaction_time():
    """Demo mode, the real StateEngine -> MusicEngine -> LightEngine chain, 8 seeds (0-7), the same
    timetable for each: awake, phase 0.2, `room` 0 for 60 s, jumps to 1 at t = 60 s, run on for 100 s.
    Loudness curve = mean over the seeds of the audio power in consecutive non-overlapping 0.5 s bins,
    square-rooted; each bin is stamped with its END time. Brightness curve = mean over the seeds of the
    per-frame mean RGB inside the circle at 10 fps (96 px), no smoothing. Averaging over seeds removes
    where a single render's pad beat happens to sit.
    Before-level = mean over the 10 s before the jump. End level = mean over 10-20 s after the jump:
    the plateau. The state engine follows the room within seconds and only afterwards, on a much longer
    time constant (guide_tau, 30 s in demo), guides energy back toward its goal, so the steady state
    of the whole run is not the response to the jump. With room at 0 the state's energy does not sit
    at 0 but at lead x goal (about 0.25-0.3), so the engines see roughly 0.3 -> 1.0.
    T90 = first time after the jump when the curve reaches before + 0.9 x (end - before), linearly
    interpolated. Pass: both T90 (sound, picture) within 4.0-7.0 s. Measured with the black-ground picture
    and [demo.light] state_tau 1.7: sound 5.6 s, picture 5.7 s (per seed 5.2-6.2); the plateau is reached well
    inside the 10-20 s window (against the whole run's last 10 s: 3.6 s and 2.7 s). With the old state_tau
    7.4 the picture's T90 was 15.1 s (the cause was not looked into).
    Recorded without asserting: each seed's own brightness T90; T90 of both curves against the final
    level of the whole run (last 10 s); the state's energy at +0, 2, 4, 7, 20 s."""
    cfg = cfg_demo()
    sr = cfg["audio"]["sample_rate"]
    rows = [dict(t=0, awake=1, room=0.0, phase=0.2, sparkle=False, acrylic=False), dict(t=JUMP, room=1.0)]
    mask = inside_mask(SMALL)
    power, bright, energy = [], [], None
    for seed in SEEDS:
        b = []
        res = render.drain(render.simulate(timetable(JUMP + AFTER, rows, seed=seed), cfg, size=SMALL, fps=SLOW_FPS),
                           lambda f: b.append(f.rgb[mask].mean()))
        w = int(BIN_S * sr)
        x = res.audio[: len(res.audio) // w * w].astype(np.float64)
        power.append((x ** 2).reshape(-1, w).mean(1))
        bright.append(b)
        if energy is None:
            energy = {dt: next(s["energy"] for t, s in res.states if t >= JUMP + dt - 1e-9) for dt in (0, 2, 4, 7, 20)}
    t_bin = (np.arange(len(power[0])) + 1) * BIN_S
    loud = np.sqrt(np.mean(power, axis=0))
    t_fr = np.arange(len(bright[0])) / SLOW_FPS
    pic = np.mean(bright, axis=0)

    out = {}
    out["loudness_s"], l0, l1 = crossing(t_bin, loud, JUMP)
    out["brightness_s"], b0, b1 = crossing(t_fr, pic, JUMP)
    out["loudness_levels_rms"] = dict(before=l0, end=l1)
    out["brightness_levels"] = dict(before=b0, end=b1)
    out["brightness_s_per_seed"] = [crossing(t_fr, np.array(b), JUMP)[0] for b in bright]
    out["loudness_s_vs_final_level"] = crossing(t_bin, loud, JUMP, end=None)[0]
    out["brightness_s_vs_final_level"] = crossing(t_fr, pic, JUMP, end=None)[0]
    out["energy_at_jump_plus_s"] = energy

    passed = all(4.0 <= out[k] <= 7.0 for k in ("loudness_s", "brightness_s"))
    record("reaction_time", passed, seeds=len(SEEDS), jump_s=JUMP, band_s=[4.0, 7.0], **out)
    assert 4.0 <= out["loudness_s"] <= 7.0, out
    assert 4.0 <= out["brightness_s"] <= 7.0, out


# ---------------------------------------------------------------- direction

POINTS, DIR_SEEDS = (0.1, 0.3, 0.5, 0.7, 0.9), (7, 8)


def steady(energy, phase, seed, seconds=40.0, tail=20.0):
    """Feed one fixed state dict to MusicEngine (no StateEngine) for `seconds`; return the linear RMS
    of the audio over the last `tail` s."""
    cfg = cfg_demo()
    sr, block = cfg["audio"]["sample_rate"], cfg["audio"]["block"]
    state = dict(mode="demo", awake=1, awake_level=1.0, energy=energy, presence=1.0, phase=phase,
                 volume=0.7, sparkle=False, acrylic=False)
    music = MusicEngine(cfg, seed)
    audio = [music.render(block, state) for _ in range(int(seconds * sr / block))]
    x = np.concatenate(audio)[-int(tail * sr):].astype(np.float64)
    return float(np.sqrt((x ** 2).mean()))


def averaged(energy, phase):
    return float(np.mean([steady(energy, phase, s) for s in DIR_SEEDS]))


def test_direction():
    """Fixed state dicts (awake_level 1, volume 0.7, sparkle off) go straight to MusicEngine, 40 s each, for
    seeds 7 and 8, results averaged. Steady-state loudness = linear RMS over the last 20 s. Pass: it strictly
    increases with energy 0.1 < 0.3 < 0.5 < 0.7 < 0.9 (phase 0.2) and strictly decreases with phase
    0.1 < 0.3 < 0.5 < 0.7 < 0.9 (energy 0.6). (The picture's directions are test_light_direction.)"""
    by_energy = [averaged(e, 0.2) for e in POINTS]
    by_phase = [averaged(0.6, p) for p in POINTS]

    def strictly(v, sign):
        return all(sign * (b - a) > 0 for a, b in zip(v, v[1:]))

    checks = dict(loudness_up_with_energy=strictly(by_energy, 1), loudness_down_with_phase=strictly(by_phase, -1))
    record("direction", all(checks.values()), checks=checks, points=POINTS, seeds=DIR_SEEDS,
           loudness_rms_by_energy_at_phase_0_2=by_energy, loudness_rms_by_phase_at_energy_0_6=by_phase)
    assert all(checks.values()), (checks, by_energy, by_phase)


# ---------------------------------------------------------------- audio quality

HF_HZ, LF_HZ = 8000.0, 150.0
D2_FACTOR = 10.0            # click: |second difference| > 10 x the local RMS of the second difference
D2_WINDOW_S = 0.04          # local = +-40 ms
D2_FLOOR = 1e-5             # local scale never taken below -100 dBFS (silence has scale 0)
HF_ABS = 1e-3               # no sample of the >8 kHz band above -60 dBFS
LF_MAX_DB = -30.0           # energy below 150 Hz at most -30 dB of the total
JUMP_FACTOR, JUMP_WINDOW_S = 1.5, 0.1   # see test_no_click_at_awake_steps
THRESHOLDS = dict(d2_factor=D2_FACTOR, hf_abs=HF_ABS, hf_hz=HF_HZ, lf_hz=LF_HZ, lf_max_db=LF_MAX_DB)


def local_rms(x, half):
    c = np.concatenate([[0.0], np.cumsum(x ** 2)])
    i = np.arange(len(x))
    lo, hi = np.maximum(i - half, 0), np.minimum(i + half + 1, len(x))
    return np.sqrt((c[hi] - c[lo]) / (hi - lo))


def audio_quality(audio, change_times, cfg):
    """Peak, click numbers (second difference, high band) and low-end share of `audio`."""
    sr, block = cfg["audio"]["sample_rate"], cfg["audio"]["block"]
    x = audio.astype(np.float64)
    out = dict(peak=float(np.abs(x).max()), limit_knee=cfg["music"]["limit_knee"],
               limit_ceiling=cfg["music"]["limit_ceiling"])

    dd = np.diff(x, 2)                                   # dd[i] belongs to sample i + 1
    ratio = np.abs(dd) / np.maximum(local_rms(dd, int(D2_WINDOW_S * sr)), D2_FLOOR)
    centre = np.arange(len(dd)) + 1
    at_edge = np.abs(centre - np.round(centre / block) * block) <= 1
    at_change = np.zeros(len(dd), bool)
    for t in change_times:
        s = int(t * sr)
        at_change[max(s - 1, 0): s + int(0.3 * sr)] = True      # the state needs ~0.1-0.3 s to move
    out["d2_ratio_max"] = dict(all=float(ratio.max()), block_edges=float(ratio[at_edge].max()),
                               change_times=float(ratio[at_change].max()) if at_change.any() else None)
    out["d2_ratio_count_over"] = int((ratio > D2_FACTOR).sum())

    hf = signal.sosfilt(signal.butter(4, HF_HZ, "highpass", fs=sr, output="sos"), x)
    out["hf_peak"] = float(np.abs(hf).max())
    out["hf_energy_db_vs_total"] = float(10 * np.log10(max((hf ** 2).sum(), 1e-30) / (x ** 2).sum()))

    f, p = signal.welch(x, sr, nperseg=16384)
    out["below_150hz_db_vs_total"] = float(10 * np.log10(max(p[f < LF_HZ].sum(), 1e-30) / p.sum()))
    return out




def check_audio(res, tt, peak_cap, peak_label):
    m = audio_quality(res.audio, [row["t"] for row in tt["at"]], cfg_demo())
    ok = dict(no_clipping=m["peak"] <= peak_cap and m["peak"] < 1.0,
              no_clicks=m["d2_ratio_count_over"] == 0 and m["hf_peak"] <= HF_ABS,
              low_end_negligible=m["below_150hz_db_vs_total"] <= LF_MAX_DB)
    m["peak_cap"], m["peak_cap_is"] = peak_cap, peak_label
    return ok, m


def test_click_detector_catches_a_click():
    """Self-test of the click detector in audio_quality: a 300 Hz tone of amplitude 0.2 with a 2 % step
    (0.004) added from one sample on must be flagged; the clean tone must not."""
    sr = cfg_demo()["audio"]["sample_rate"]
    x = 0.2 * np.sin(2 * np.pi * 300 * np.arange(4 * sr) / sr)
    flagged = {}
    for label, y in (("clean", x), ("step", x + 0.004 * (np.arange(len(x)) >= 2 * sr))):
        flagged[label] = audio_quality(y.astype(np.float32), [2.0], cfg_demo())["d2_ratio_count_over"]
    record("click_detector_selftest", flagged["clean"] == 0 and flagged["step"] > 0, flagged_samples=flagged)
    assert flagged["clean"] == 0 and flagged["step"] > 0, flagged


def test_audio_quality_morning(morning_run):
    """Over the full `morning` timetable (114 s, 48 kHz mono). No clipping: the peak stays at or below
    [music] limit_knee, i.e. the limiter never engages (and is below 1.0). No clicks: (a) the second difference of the signal at every sample must stay below 10 x its
    own local RMS (+-40 ms, floored at 1e-5). What this detects: a step of height h is flagged when
    h > 10 x the local RMS of the second difference; for a sine of amplitude A at f that RMS is about
    0.7 A (2 pi f / sr)^2, so it catches steps of about 1.1 % of A at 300 Hz and 0.1 % at 100 Hz but
    only about 12 % at 1 kHz. It is a detector for steps in low-mid tonal content, not for everything;
    (b) no sample of the signal high-passed above 8 kHz (4th-order Butterworth) exceeds 1e-3
    (-60 dBFS), which catches sharp edges whatever the content. Both are also reported at block edges
    (+-1 sample) and in the 0.3 s after every timetable change.
    Low end: Welch energy below 150 Hz is at most -30 dB of the total."""
    res, _ = morning_run
    ok, m = check_audio(res, render.load_timetable(common.ROOT / "timetables" / "morning.toml"),
                        cfg_demo()["music"]["limit_knee"], "limit_knee")
    record("audio_quality_morning", all(ok.values()), checks=ok, thresholds=THRESHOLDS, **m)
    assert all(ok.values()), (ok, m)


def test_audio_quality_stress(stress_run):
    """Over a 70 s stress timetable with abrupt jumps of room (0/1), volume (0/1), awake (including a
    0.5 s needle flap), sparkle (including 1 s flaps) and phase (0/1). No clipping: peak below 1.0 and at
    or below [music] limit_ceiling (the limiter may engage here). No clicks: (a) the second difference of the signal at every sample must stay below 10 x its
    own local RMS (+-40 ms, floored at 1e-5). What this detects: a step of height h is flagged when
    h > 10 x the local RMS of the second difference; for a sine of amplitude A at f that RMS is about
    0.7 A (2 pi f / sr)^2, so it catches steps of about 1.1 % of A at 300 Hz and 0.1 % at 100 Hz but
    only about 12 % at 1 kHz. It is a detector for steps in low-mid tonal content, not for everything;
    (b) no sample of the signal high-passed above 8 kHz (4th-order Butterworth) exceeds 1e-3
    (-60 dBFS), which catches sharp edges whatever the content. Both are also reported at block edges
    (+-1 sample) and in the 0.3 s after every timetable change.
    Low end: as in the morning test."""
    res, _ = stress_run
    ok, m = check_audio(res, STRESS, cfg_demo()["music"]["limit_ceiling"], "limit_ceiling")
    record("audio_quality_stress", all(ok.values()), checks=ok, thresholds=THRESHOLDS, **m)
    assert all(ok.values()), (ok, m)


def awake_level_at(t):
    """The awake_level fed to the music engine at time t: steps and 10 Hz staircase ramps."""
    tq = math.floor(t * 10 + 1e-9) / 10
    if tq < 15:
        return 1.0
    if tq < 18:
        return 0.0                                   # step down 1 -> 0 at 15 s
    if tq < 26:
        return 1.0                                   # step up 0 -> 1 at 18 s
    if tq < 26.5:
        return 1.0 - (tq - 26) / 0.5                 # 0.5 s ramp down
    if tq < 29:
        return 0.0
    if tq < 37:
        return 1.0                                   # step up at 29 s
    if tq < 39:
        return 1.0 - (tq - 37) / 2.0                 # 2 s ramp down
    return 0.0


def test_no_click_at_awake_steps():
    """MusicEngine alone (no StateEngine), state dicts fed straight in each 1024-sample block:
    energy 0.6, phase 0.2, volume 0.7, sparkle off, and awake_level as a function of time: 1 (steady
    sound, 15 s), a one-block step 1 -> 0 at 15 s, a one-block step 0 -> 1 at 18 s, steady to 26 s, a
    0.5 s ramp down to 0 (10 Hz staircase, like the state engine's), 0 until 29 s, step up, steady to
    37 s, a 2 s ramp down to 0, 0 until 42 s. (1) the click detectors of the audio-quality tests
    (second difference, high band) report nothing over the whole 42 s, with the awake-level events
    as the change times. (2) Cut rule, for each block where awake_level first reaches 0 (the
    step-down at 15 s and the ends of the two ramps), with s0 the first sample of that block: the
    largest |x[n+1] - x[n]| for n from s0 - 1 to s0 + 0.1 s must be at most 1.5 x the largest
    sample-to-sample difference in the 0.1 s before s0. (3) every sample of every block rendered with
    awake_level == 0 is exactly 0, with one allowance: after the one-block step 1 -> 0 (which the
    state engine never produces; it stands for `state` restarting mid-play) the engine may take up to
    [music] needle_min_seconds, plus one block, to fade out instead of cutting. After a ramp there is
    no allowance."""
    cfg = cfg_demo()
    sr, block = cfg["audio"]["sample_rate"], cfg["audio"]["block"]
    state = dict(mode="demo", awake=1, energy=0.6, presence=1.0, phase=0.2, volume=0.7, sparkle=False, acrylic=False)
    music = MusicEngine(cfg, 3)
    chunks, levels = [], []
    for b in range(int(42 * sr / block)):
        level = awake_level_at(b * block / sr)
        levels.append(level)
        chunks.append(music.render(block, dict(state, awake_level=level)))
    x = np.concatenate(chunks).astype(np.float64)

    zeros = [b for b in range(1, len(levels)) if levels[b] == 0.0 and levels[b - 1] > 0.0]
    n = int(JUMP_WINDOW_S * sr)
    cuts = []
    for b in zeros:
        s0 = b * block
        pre = np.abs(np.diff(x[s0 - n: s0])).max()
        post = np.abs(np.diff(x[s0 - 1: s0 + n])).max()
        cuts.append(dict(t=s0 / sr, pre_max_step=float(pre), post_max_step=float(post), ratio=float(post / max(pre, 1e-12))))
    grace = int(cfg["music"]["needle_min_seconds"] * sr / block) + 1      # blocks, after an abrupt step only
    fading = {b + k for b in zeros if levels[b - 1] == 1.0 for k in range(grace + 1)}
    silent = int(sum(np.count_nonzero(x[b * block:(b + 1) * block])
                     for b, v in enumerate(levels) if v == 0.0 and b not in fading))
    m = audio_quality(x.astype(np.float32), [15.0, 18.0, 26.0, 29.0, 37.0], cfg)

    ok = dict(no_clicks=m["d2_ratio_count_over"] == 0 and m["hf_peak"] <= HF_ABS,
              cut_rule=len(cuts) == 3 and all(c["ratio"] <= JUMP_FACTOR for c in cuts),
              exact_zero_when_awake_level_0=silent == 0)
    record("no_click_at_awake_steps", all(ok.values()), checks=ok, cuts=cuts, rule_factor=JUMP_FACTOR,
           rule_window_s=JUMP_WINDOW_S, nonzero_samples_in_silent_blocks=silent, thresholds=THRESHOLDS,
           d2_ratio_max=m["d2_ratio_max"], d2_ratio_count_over=m["d2_ratio_count_over"], hf_peak=m["hf_peak"])
    assert all(ok.values()), (ok, cuts, m)


# ---------------------------------------------------------------- sparkle

SPARK_LEVEL_DB = (-10.0, -8.0)      # median level of the sparkle notes re the bed, per state, speaker + ear model
SPARK_MAX_DB = -6.0                 # no single note louder than this re the bed
SPARK_STATES = {(1.0, 0.0): 150.0, (0.6, 0.2): 150.0, (0.2, 0.2): 150.0, (0.1, 1.0): 240.0}   # (energy, phase): seconds
SPARK_BUSY_GAP_S = (4.0, 7.0)       # at energy 1, phase 0 (the busiest): smallest gap, mean gap at least


def speaker_ear(x, sr):
    """A model of the screen's small speaker and the ear, not a measurement: 2nd-order 400 Hz high-pass,
    then A-weighting (IEC 61672 poles)."""
    x = signal.sosfilt(signal.butter(2, 400.0, "hp", fs=sr, output="sos"), x)
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    p = [-2 * np.pi * f1] * 2 + [-2 * np.pi * f4] * 2 + [-2 * np.pi * f2, -2 * np.pi * f3]
    z, p, k = signal.bilinear_zpk([0, 0, 0, 0], p, (2 * np.pi * f4) ** 2 * 10 ** (1.9997 / 20), sr)
    return signal.sosfilt(signal.zpk2sos(z, p, k), x)


def sparkle_run(cfg, energy, phase, seconds, seed=3):
    """One fixed state (awake_level 1, volume 0.5) rendered with sparkle on and off. Returns the bed, the
    sparkle alone (on - off) and, per note, (first sample of the block in which spark_seq stepped, spark_pos)."""
    sr, block = cfg["audio"]["sample_rate"], cfg["audio"]["block"]
    state = dict(awake_level=1.0, energy=energy, phase=phase, volume=0.5)
    runs = {}
    for on in (True, False):
        music, chunks, notes = MusicEngine(cfg, seed), [], []
        for b in range(int(seconds * sr / block)):
            chunks.append(music.render(block, dict(state, sparkle=on)))
            layers = music.layers()
            if layers["spark_seq"] > len(notes):
                notes.append((b * block, layers["spark_pos"]))
        runs[on] = (np.concatenate(chunks).astype(np.float64), notes)
    (x_on, notes), (bed, _) = runs[True], runs[False]
    assert max(np.abs(x_on).max(), np.abs(bed).max()) < cfg["music"]["limit_knee"]
    return bed, x_on - bed, notes


def test_sparkle():
    """MusicEngine alone, seed 3, four fixed states (energy, phase) = busiest (1, 0), active (0.6, 0.2), quiet
    (0.2, 0.2) and night (0.1, 1), 150 s each (night 240 s), each rendered twice: sparkle on and off. The bed is
    the same in both (the sparkle draws from its own random stream and the reverb is linear; both runs stay
    below limit_knee, asserted), so on - off is the sparkle alone, dry plus its reverb. A note starts in the
    block where layers()["spark_seq"] steps; its pitch is read back from spark_pos (0 = lowest, 1 = highest
    of sparkle_notes, log scale). Level of a note = the highest 50 ms RMS of the sparkle alone in the 1 s
    from the start of that block, relative to the RMS of the bed over the 2 s centred there, both through
    speaker_ear(). Notes within 1 s of either end are not levelled. Pass: in every state the median level
    is within -10..-8 dB and no note is above -6 dB; the lowest sparkle note is above the highest note of
    every chord (from the config); no note repeats the one before it; at (1, 0) the smallest gap between
    notes is at least 4 s and the mean gap at least 7 s."""
    cfg = cfg_demo()
    sr = cfg["audio"]["sample_rate"]
    st = cfg["styles"][cfg["state"]["style"]]["music"]
    ratio = lambda r: float(Fraction(str(r)))
    sparks = sorted(st["tonic_hz"] * ratio(r) for r in st["sparkle_notes"])
    bed_top = max(st["tonic_hz"] * ratio(r) for chord in st["chords"] for r in chord)
    w, out, ok = int(0.05 * sr), {}, {"above_bed": sparks[0] > bed_top}
    for (e, p), seconds in SPARK_STATES.items():
        bed, spark, notes = sparkle_run(cfg, e, p, seconds)
        spark_w, bed_w = speaker_ear(spark, sr), speaker_ear(bed, sr)
        levels = []
        for i, _ in notes:
            if sr <= i <= len(bed) - 2 * sr:
                c = np.concatenate([[0.0], np.cumsum(spark_w[i:i + sr] ** 2)])
                levels.append(20 * np.log10(np.sqrt(((c[w:] - c[:-w]) / w).max()) / np.sqrt(np.mean(bed_w[i - sr:i + sr] ** 2))))
        pitches = [round(sparks[0] * (sparks[-1] / sparks[0]) ** pos) for _, pos in notes]
        gaps = np.diff([i for i, _ in notes]) / sr
        key = f"e{e}_p{p}"
        out[key] = dict(notes=len(notes), level_db_median=float(np.median(levels)), level_db_max=float(np.max(levels)),
                        level_db=levels, pitches_hz=pitches, gap_min_s=float(gaps.min()), gap_mean_s=float(gaps.mean()))
        ok[f"level_{key}"] = (len(levels) >= 5 and SPARK_LEVEL_DB[0] <= out[key]["level_db_median"] <= SPARK_LEVEL_DB[1]
                              and out[key]["level_db_max"] <= SPARK_MAX_DB)
        ok[f"no_repeat_{key}"] = all(a != b for a, b in zip(pitches, pitches[1:]))
        if (e, p) == (1.0, 0.0):
            ok["sparse"] = gaps.min() >= SPARK_BUSY_GAP_S[0] and gaps.mean() >= SPARK_BUSY_GAP_S[1]
    record("sparkle", all(ok.values()), checks=ok, level_band_db=SPARK_LEVEL_DB, max_db=SPARK_MAX_DB,
           busy_gap_s=SPARK_BUSY_GAP_S, sparkle_hz=sparks, bed_top_hz=bed_top, **out)
    assert all(ok.values()), (ok, out)


# ---------------------------------------------------------------- silence

def silence_numbers(res, stats):
    """Audio samples and frame pixels that are not 0 while awake_level == 0."""
    block = cfg_demo()["audio"]["block"]
    blocks_silent = [i for i, (_, a, _) in enumerate(res.blocks) if a == 0.0]
    bad_samples = sum(int(np.count_nonzero(res.audio[i * block:(i + 1) * block])) for i in blocks_silent)
    frames_silent = [s for s in stats if s[1] == 0.0]
    bad_pixels_frames = sum(1 for s in frames_silent if s[2] != 0)
    return dict(silent_blocks=len(blocks_silent), nonzero_samples_in_silent_blocks=bad_samples,
                silent_frames=len(frames_silent), frames_with_nonzero_pixel=bad_pixels_frames,
                nonsilent_blocks=len(res.blocks) - len(blocks_silent),
                audible_peak=float(np.abs(res.audio).max()))


def test_silence(morning_run, stress_run):
    """In the `morning` and the stress runs (small frames), every audio block rendered while the
    state's awake_level == 0 (before the needle drop, after the lift has finished) must contain
    only exact zeros, and every video frame drawn while awake_level == 0 must have every pixel
    exactly 0. The run must contain such blocks and frames, and also sound, or the test is void. This is the
    case of a normal ramp from the state engine (awake_level reaching 0 through the 10 Hz staircase)."""
    m = {"morning": silence_numbers(*morning_run), "stress": silence_numbers(*stress_run)}
    ok = all(v["nonzero_samples_in_silent_blocks"] == 0 and v["frames_with_nonzero_pixel"] == 0
             and v["silent_blocks"] > 0 and v["silent_frames"] > 0 and v["audible_peak"] > 0 for v in m.values())
    record("silence", ok, **m)
    assert ok, m


# ---------------------------------------------------------------- correspondence

SIZE_CORR, CORR_SECONDS, CORR_DT = 128, 0.5, 0.1
CORR_STATES = {"平常": (0.5, 0.5), "专注": (0.35, 0.62)}      # (energy, tone): bodies that do not flood the window
CORR_SEEDS = (3, 11)
CORR_STEPS = [k / 10 for k in range(11)]     # the levels a layer is walked through: 0, 0.1, ... 1
OTHERS = 0.5                  # the other three layers' level during a walk
PRESENT_FIELD = 0.3           # a mass "is" where its layer_field at level 1 is at least this
ABSENT_FIELD = 1e-3           # a mass "is not" where it is at most this, and at least ABSENT_MARGIN_PX from where it is
ABSENT_MARGIN_PX = 8          # about 3 sigma of the brightness blur (fog) at this size
MIN_REGION_PX = 100           # fewer than this and the state has no such mass worth checking: the test is void
MIN_STEP = 0.05               # grey levels (0-255) the region's mean must gain at each 0.1 of level (measured: 0.077 at the least, where the mass sits in a bright overlap that is nearly saturated; 0.2-1.1 elsewhere)
SLACK = 1                     # levels: 8-bit rounding, for "no pixel darker" and "nothing changed where the mass is absent"
MIN_ABSENT_AREA = 0.01        # of the circle; with less, "absent" is not checked


def corr_frame(a, v, levels, seed):
    """The frame as int RGB and every music layer's field, for fixed a, v and the layers' levels."""
    light = LightEngine(cfg_demo(), SIZE_CORR, seed)
    state = dict(awake_level=1.0, energy=a, tone=v, phase=0.0)
    for _ in range(int(CORR_SECONDS / CORR_DT)):      # the same number of frames every time: the same morph time
        frame = light.render(CORR_DT, state, dict(levels=levels))
    return frame.astype(np.int64), [light.layer_field(i).copy() for i in range(4)]


def raised(i, level):
    levels = [OTHERS] * 4
    levels[i] = level
    return levels


def walk(a, v, i, seed):
    """Walk music layer i's level through CORR_STEPS. Returns (what was measured, whether everything passes)."""
    mask = inside_mask(SIZE_CORR)
    frames = [corr_frame(a, v, raised(i, level), seed) for level in CORR_STEPS]
    region = (frames[-1][1][i] >= PRESENT_FIELD) & mask
    lit = frames[-1][1][i] > ABSENT_FIELD
    absent = (ndimage.distance_transform_edt(~lit) > ABSENT_MARGIN_PX) & mask
    grey = [float(f.mean(2)[region].mean()) for f, _ in frames] if region.any() else []
    darker = min(int((b[0] - a_[0]).min()) for a_, b in zip(frames, frames[1:]))
    own_fall = min(float((b[1][i] - a_[1][i]).min()) for a_, b in zip(frames, frames[1:]))
    others = max(float(np.abs(f[1][j] - frames[0][1][j]).max()) for f in frames for j in range(4) if j != i)
    absent_change = int(np.abs(frames[-1][0] - frames[0][0])[absent].max()) if absent.any() else None
    out = dict(region_px=int(region.sum()), grey_by_level=grey, min_grey_step=min(b - a_ for a_, b in zip(grey, grey[1:])) if grey else None,
               most_darkening_of_any_pixel=darker, own_field_min_step_any_pixel=own_fall,
               other_layers_field_max_change=others, absent_px=int(absent.sum()), absent_max_change=absent_change)
    good = (region.sum() >= MIN_REGION_PX and all(b - a_ >= MIN_STEP for a_, b in zip(grey, grey[1:]))
            and darker >= -SLACK and own_fall >= 0 and others == 0.0
            and absent.sum() >= MIN_ABSENT_AREA * mask.sum() and absent_change <= SLACK)
    return out, bool(good)


def chroma_is_constant(a, v, seed):
    """White-box: through the engine's own field(), breathing one mass from level 1 to 0 leaves the chromaticity
    (linear RGB / its sum) of every pixel alone: only the brightness moves. Returns the largest change."""
    light = LightEngine(cfg_demo(), SIZE_CORR, seed)
    worst = 0.0
    for m in range(4):
        breath = np.ones(4)
        up, _ = light._field(light.time, a, v, breath, 1.0)
        breath[m] = 0.5
        down, _ = light._field(light.time, a, v, breath, 1.0)
        seen = up.sum(0) > 1e-3
        worst = max(worst, float(np.abs(up / np.maximum(up.sum(0), 1e-9) - down / np.maximum(down.sum(0), 1e-9))[:, seen].max()))
        assert (down <= up + 1e-7).all()
    return worst


def test_correspondence():
    """A music layer that gets louder only brightens and swells its own mass of light, and nothing else changes.

    LightEngine alone, awake_level 1, phase 0, fixed energy and tone, music layer i's level walked through
    0, 0.1, ... 1.0 (11 points) while the other three stay at 0.5; each frame is the engine's first frames at
    the same dt, so the morph time is the same. States: 平常 (energy 0.5, tone 0.5) and 专注 (0.35, 0.62), where
    the body does not flood the window; seeds 3 and 11; all four layers. layer_field(i) is the light term of
    the mass bound to layer i. Region of a layer = pixels where its layer_field at level 1 is >= 0.3. Absent =
    pixels inside the circle where it is <= 0.001 and that are at least 8 px from any pixel where it is not
    (the picture is blurred a little, so just outside a mass the picture does follow it).
    Pass, at every one of the 10 steps of every walk:
      - the mean grey (0-255) over the region rises by at least 0.05;
      - no pixel of the picture gets darker (by more than 1 level, the 8-bit rounding);
      - layer_field(i) does not fall at any pixel;
      - layer_field of the other three layers is exactly what it was at the first step;
    and over the whole walk 0 -> 1: the picture changes by at most 1 level wherever the mass is absent. Each
    layer's region must be at least 100 px and its absent area at least 1 % of the circle, or the check is void.
    White-box, in linear light: breathing one mass changes no pixel's chromaticity (the hue stays) and
    never makes any channel darker."""
    out, ok = {}, {}
    for name, (a, v) in CORR_STATES.items():
        for seed in CORR_SEEDS:
            for i in range(4):
                measured, passed = walk(a, v, i, seed)
                out[f"{name}_seed{seed}_layer{i}"], ok[f"{name}_seed{seed}_layer{i}"] = measured, passed
            drift = chroma_is_constant(a, v, seed)
            out[f"{name}_seed{seed}_chromaticity_change"], ok[f"{name}_seed{seed}_chromaticity"] = drift, drift < 1e-5
    record("correspondence", all(ok.values()), checks=ok, thresholds=dict(
        present_field=PRESENT_FIELD, absent_field=ABSENT_FIELD, absent_margin_px=ABSENT_MARGIN_PX, min_step=MIN_STEP,
        slack_levels=SLACK, min_region_px=MIN_REGION_PX, min_absent_area=MIN_ABSENT_AREA, steps=CORR_STEPS, others_level=OTHERS), **out)
    assert all(ok.values()), (ok, out)


# ---------------------------------------------------------------- the picture's directions

LD_SEEDS, LD_POINTS, LD_SECONDS = (0, 1, 2), (0.1, 0.3, 0.5, 0.7, 0.9), 3.0
LIT_GREY = 8                  # a pixel is lit when its mean RGB is above this (0-255)
SPEED_RATIO_MIN = 3.0         # morph time gained at energy 0.9 over energy 0.1 (the config's speed range gives 3.3)


def settled(a, v, seed, size=SIZE_CORR, phase=0.0, seconds=LD_SECONDS):
    light = LightEngine(cfg_demo(), size, seed)
    state = dict(awake_level=1.0, energy=a, tone=v, phase=phase)
    for _ in range(int(seconds / CORR_DT)):
        frame = light.render(CORR_DT, state, dict(levels=[0.7] * 4))
    return frame, light


def test_light_direction():
    """LightEngine alone, awake_level 1, phase 0, all layer levels 0.7, 3 s, seeds 0-2, results averaged over the
    seeds. Tone (valence) sets the brightness: the mean RGB inside the circle strictly increases with tone
    0.1 < 0.3 < 0.5 < 0.7 < 0.9 at energy 0.5 and at energy 0.8. Energy (arousal) sets how far the light spreads:
    the fraction of the circle whose mean RGB is above 8 strictly increases with energy 0.1 < 0.3 < 0.5 < 0.7 < 0.9
    at tone 0.5 and at tone 0.8. Energy also sets the pace: the morph time gained over 10 s at energy 0.9 is more
    than 3 times the gain at energy 0.1 (the same engine, same dt)."""
    mask = inside_mask(SIZE_CORR)
    mean = lambda f: float(np.mean([f(s) for s in LD_SEEDS]))
    by_tone = {a: [mean(lambda s: settled(a, v, s)[0][mask].mean()) for v in LD_POINTS] for a in (0.5, 0.8)}
    by_energy = {v: [mean(lambda s: (settled(a, v, s)[0].mean(2) > LIT_GREY)[mask].mean()) for a in LD_POINTS] for v in (0.5, 0.8)}
    gain = {}
    for a in (0.1, 0.9):
        light = LightEngine(cfg_demo(), 32, 0)
        t0 = light.time
        for _ in range(100):
            light.render(0.1, dict(awake_level=1.0, energy=a, tone=0.5, phase=0.0), None)
        gain[a] = light.time - t0
    rising = lambda v: all(b > a for a, b in zip(v, v[1:]))
    checks = {**{f"brightness_up_with_tone_at_energy_{a}": rising(v) for a, v in by_tone.items()},
              **{f"lit_area_up_with_energy_at_tone_{v}": rising(r) for v, r in by_energy.items()},
              "pace_up_with_energy": gain[0.9] > SPEED_RATIO_MIN * gain[0.1]}
    record("light_direction", all(checks.values()), checks=checks, points=LD_POINTS, seeds=LD_SEEDS,
           mean_rgb_by_tone={str(a): v for a, v in by_tone.items()},
           lit_fraction_by_energy={str(v): r for v, r in by_energy.items()}, morph_time_gain_10s={str(a): g for a, g in gain.items()})
    assert all(checks.values()), (checks, by_tone, by_energy, gain)


def mean_hue_deg(frame, mask):
    """Hue angle in OKLab (degrees) of the mean (a, b) over the lit pixels of a frame."""
    lit = (frame.mean(2) > LIT_GREY) & mask
    lab = np.cbrt(_srgb_to_linear(frame[lit] / 255.0) @ M1.T) @ M2.T
    return float(np.degrees(np.arctan2(lab[:, 2].mean(), lab[:, 1].mean())))


def hue_gap(x, y):
    return abs((x - y + 180.0) % 360.0 - 180.0)


def test_corner_states_have_their_own_colour():
    """The four corners of the energy x tone plane (明快 0.9/0.9, 安宁 0.1/0.9, 低沉 0.1/0.1, 紧绷 0.9/0.1),
    LightEngine alone, awake_level 1, 3 s and again at 10 s, seeds 0-2: the OKLab hue of the mean colour of the lit
    pixels (mean RGB above 8) is nearest to that corner's own colour in the config and within 20 degrees of it."""
    look = cfg_demo()["styles"]["mist"]["light"]
    hues = [float(np.degrees(np.arctan2(lab[2], lab[1]))) for lab in map(_oklab, look["colours"])]
    mask = inside_mask(SIZE_CORR)
    corners = {0: (0.9, 0.9), 1: (0.1, 0.9), 2: (0.1, 0.1), 3: (0.9, 0.1)}
    out, ok = {}, {}
    for mass, (a, v) in corners.items():
        seen = [mean_hue_deg(settled(a, v, s, seconds=sec)[0], mask) for s in LD_SEEDS for sec in (3.0, 10.0)]
        gaps = [[hue_gap(h, x) for x in hues] for h in seen]
        out[str(mass)] = dict(own_hue=hues[mass], seen=seen, gap_to_own=[g[mass] for g in gaps])
        ok[str(mass)] = all(int(np.argmin(g)) == mass and g[mass] <= 20.0 for g in gaps)
    record("corner_colours", all(ok.values()), checks=ok, **out)
    assert all(ok.values()), (ok, out)


# ---------------------------------------------------------------- circle

def test_circle():
    """Through the real chain (small frames, 96 px and an odd 97 px), a 40 s timetable with the needle
    dropping, room active, sparkle on and acrylic switched on at 20 s: every pixel of every frame
    outside the inscribed circle (centre distance > size / 2) must be exactly 0, with acrylic off
    and with acrylic on. The circle must also not be empty (mean inside > 0 in some frame)."""
    rows = [dict(t=0, awake=1, room=0.9, phase=0.2, sparkle=True, acrylic=False), dict(t=20, acrylic=True),
            dict(t=30, phase=1.0)]
    out, ok = {}, True
    for size in (SMALL, 97):
        mask = inside_mask(size)
        n = dict(frames=0, frames_acrylic=0, outside_nonzero_px=0, inside_max_mean=0.0)

        def each(f):
            n["frames"] += 1
            n["frames_acrylic"] += bool(f.state["acrylic"])
            n["outside_nonzero_px"] += int(np.count_nonzero(f.rgb[~mask]))
            n["inside_max_mean"] = max(n["inside_max_mean"], float(f.rgb[mask].mean()))

        render.drain(render.simulate(timetable(40.0, rows, seed=9), cfg_demo(), size=size, fps=SLOW_FPS, frames=True), each)
        out[f"size_{size}"] = n
        ok = ok and n["outside_nonzero_px"] == 0 and n["frames_acrylic"] > 0 and n["inside_max_mean"] > 0
    record("circle", ok, **out)
    assert ok, out
