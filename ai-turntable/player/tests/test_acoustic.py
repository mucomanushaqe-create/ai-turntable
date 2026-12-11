import json

import numpy as np
import pytest

import common
import voice
import voice_engine
from voice_engine import Acoustic, Reader

VOICE = common.load_config("live")["voice"]
RATE = VOICE["sample_rate"]
NAMES = [f["name"] for f in VOICE["acoustic"]["features"]]


def cfg(**over):
    return {**VOICE, "acoustic": {**VOICE["acoustic"], **over}}


def voiced(f0, amp, seconds=3.0, beat=3.0, wobble=3.0):
    """A synthetic vowel: harmonics of f0 (swinging +-`wobble` semitones, 0.7 times a second, like intonation) with a
    loudness wave of `beat` per second, like syllables."""
    t = np.arange(round(seconds * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(f0 * 2 ** (wobble * np.sin(2 * np.pi * 0.7 * t) / 12)) / RATE
    x = sum(np.sin(k * phase) / k for k in range(1, 12))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * beat * t)
    return (x * env * amp / 3).astype(np.float32)


def noise(seconds=3.0, rms=0.1):
    return (np.random.default_rng(0).standard_normal(round(seconds * RATE)) * rms).astype(np.float32)


class Model:
    def __call__(self, samples):
        return 0.5, 0.5


def reader(**over):
    return Reader(cfg(**over), model=Model())


def usual(acoustic, n=30):
    """A baseline of one person's ordinary speech: pitch and loudness wander a little."""
    rng = np.random.default_rng(1)
    for _ in range(n):
        acoustic.read(voiced(150 * rng.uniform(0.95, 1.05), 0.1 * rng.uniform(0.8, 1.2)), 1.0)


def test_features_come_out_for_a_voiced_signal():
    a = Acoustic(cfg(), RATE)
    assert a.ready and a.status == "on"
    got = a.read(voiced(150, 0.1), 1.0)
    assert set(got["features"]) == set(NAMES)
    assert got["arousal"] == 0.5                              # no baseline yet: nothing to compare with
    f = got["features"]
    assert f["pitch"]["value"] == pytest.approx(12 * np.log2(150 / 27.5), abs=1.0)     # F0 in semitones above 27.5 Hz
    assert 2.0 < f["rate"]["value"] < 4.0                     # the 3-per-second loudness wave
    assert 0.8 < f["voiced_share"]["value"] <= 1.0
    assert all(v["z"] == 0.0 for v in f.values()) and got["trust"] == 0.0
    assert 2.0 < f["pitch_range"]["value"] < 8.0              # the +-3 semitone swing shows up as a range
    flat = a.read(voiced(150, 0.1, wobble=0.0), 1.0)["features"]["pitch_range"]["value"]
    assert flat < 0.5 < f["pitch_range"]["value"]
    assert json.dumps(got)


def test_higher_louder_scores_above_lower_quieter_once_there_is_a_baseline():
    a = Acoustic(cfg(), RATE)
    usual(a)
    high = a.read(voiced(220, 0.3, beat=4.5, wobble=6.0), 0.0)    # weight 0: judged, but does not move the baseline
    low = a.read(voiced(110, 0.04, beat=2.0, wobble=1.0), 0.0)
    assert high["arousal"] > 0.6 > 0.4 > low["arousal"]
    assert high["features"]["pitch"]["z"] > 0 > low["features"]["pitch"]["z"]
    assert high["features"]["loudness"]["z"] > 0 > low["features"]["loudness"]["z"]
    assert high["features"]["pitch_range"]["z"] > 0 > low["features"]["pitch_range"]["z"]
    assert high["trust"] == low["trust"] > 0
    mid = a.read(voiced(150, 0.1), 0.0)
    assert abs(mid["arousal"] - 0.5) < 0.1


def test_reader_adds_acoustic_next_to_the_model_reading():
    r = reader()
    d = r.read(voiced(150, 0.1, 4.0), 20.0)
    assert {"arousal", "valence", "conf", "seconds", "acoustic"} == set(d)
    assert set(d["acoustic"]) == {"arousal", "dominance", "trust", "features"} and r.acoustic_status == "on"
    assert json.dumps(d)


def test_noise_without_voice_gives_no_acoustic_but_the_model_reading():
    r = reader()
    d = r.read(noise(), 20.0)
    assert d is not None and "acoustic" not in d
    assert r.acoustic.baseline.count == 0


def test_extraction_error_leaves_the_message_valid_without_acoustic():
    def boom(x):
        raise RuntimeError("smile broke")

    r = Reader(cfg(), model=Model())
    r.acoustic = Acoustic(cfg(), RATE, extractor=boom)
    d = r.read(voiced(150, 0.1), 20.0)
    assert d is not None and "acoustic" not in d and set(d) == {"arousal", "valence", "conf", "seconds"}
    assert "smile broke" in r.acoustic_status and r.errors == 0 and r.error == ""     # the model is untouched
    assert r.read(voiced(150, 0.1), 20.0) is not None


def test_non_finite_feature_is_an_error_not_a_reading():
    a = Acoustic(cfg(), RATE, extractor=lambda x: {c: float("nan") for f in VOICE["acoustic"]["features"]
                                                   for c in f["column"].split("*")} | {"VoicedSegmentsPerSec": 1.0, "MeanVoicedSegmentLengthSec": 1.0})
    assert a.read(voiced(150, 0.1), 1.0) is None and "not finite" in a.status and a.baseline.count == 0


def test_import_failure_leaves_the_message_valid_without_acoustic(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "opensmile", None)        # `import opensmile` now raises ImportError
    r = reader()
    d = r.read(voiced(150, 0.1), 20.0)
    assert d is not None and "acoustic" not in d and r.ready
    assert "opensmile" in r.acoustic_status and r.acoustic_status != "on"


def test_config_switch_off_gives_no_acoustic():
    r = reader(enabled=False)
    d = r.read(voiced(150, 0.1), 20.0)
    assert d is not None and "acoustic" not in d and r.acoustic_status == "off" and r.acoustic is None


def test_alive_reading_says_on_off_or_error():
    class Stub:
        ready = True
        error = ""
        errors = 0
        acoustic_status = "off"

    v = voice.Voice(VOICE, Stub(), stream_factory=lambda *a: None)
    assert v.readings()["voice_acoustic"] == "off"
    Stub.acoustic_status = "on"
    assert v.readings()["voice_acoustic"] == "on"


def test_baseline_is_kept_beside_the_model_baseline(tmp_path):
    path = tmp_path / "voice_baseline.json"
    r = Reader(cfg(), model=Model(), path=path, clock=lambda: 0.0)
    r.read(voiced(150, 0.1, 4.0), 20.0)
    r.flush()
    saved = json.loads((tmp_path / "voice_acoustic_baseline.json").read_text())
    assert set(saved["mean"]) == set(NAMES) and saved["count"] == 1
    assert set(json.loads(path.read_text())["mean"]) == {"arousal", "valence"}
    again = Reader(cfg(), model=Model(), path=path)
    assert again.acoustic.baseline.count == 1


def test_model_baseline_maths_is_unchanged():
    span, start, floor = VOICE["span_sd"], VOICE["start_sd"], VOICE["sd_floor"] * VOICE["start_sd"]
    b = voice_engine.Baseline(VOICE, None)
    assert b.update(0.5, 0.5, 1.0) == {"arousal": 0.5, "valence": 0.5, "trust": 0.0}
    young = b.update(0.5 + start, 0.5, 1.0)                   # one point of data: spread is still start_sd, z = 1
    assert young["arousal"] == pytest.approx(0.5 + 1 / (2 * span)) and young["valence"] == 0.5
    b = voice_engine.Baseline(VOICE, None)
    for _ in range(25):
        b.update(0.5, 0.5, 1.0)
    old = b.update(0.5 - 1.5 * floor, 0.5 + floor, 1.0)       # no spread at all: the floor is used, z = -1.5 and +1
    assert old["arousal"] == pytest.approx(0.5 - 1.5 / (2 * span)) and old["valence"] == pytest.approx(0.5 + 1 / (2 * span))
    assert old["trust"] == pytest.approx(25 / VOICE["baseline_segments"])


def test_one_feature_far_off_counts_at_most_span_sd():
    a = Acoustic(cfg(), RATE)
    usual(a)
    far = a.read(voiced(400, 0.02, wobble=0.0), 0.0)          # much higher, quieter, flat, slower: some z beyond span_sd
    span = VOICE["span_sd"]
    feats = far["features"]
    assert max(abs(v["z"]) for v in feats.values()) > span    # otherwise this test could not tell
    w = {f["name"]: f["weight"] for f in VOICE["acoustic"]["features"]}
    want = 0.5 + sum(w[n] * min(max(v["z"], -span), span) for n, v in feats.items()) / sum(map(abs, w.values())) / (2 * span)
    assert far["arousal"] == pytest.approx(min(max(want, 0.0), 1.0), abs=0.002)
    unclamped = 0.5 + sum(w[n] * v["z"] for n, v in feats.items()) / sum(map(abs, w.values())) / (2 * span)
    assert abs(unclamped - want) > 0.01                       # the clamp made a difference


def test_old_baseline_file_with_model_reading_only_still_loads(tmp_path):
    path = tmp_path / "voice_baseline.json"
    off = Reader(cfg(enabled=False), model=Model(), path=path, clock=lambda: 0.0)       # how the file looked before acoustic
    off.read(voiced(150, 0.1, 4.0), 20.0)
    off.flush()
    r = Reader(cfg(), model=Model(), path=path, clock=lambda: 0.0)
    assert r.baseline.count == 1 and r.acoustic.baseline.count == 0 and not r.acoustic.baseline.discarded
    assert r.read(voiced(150, 0.1, 4.0), 20.0)["acoustic"]["arousal"] == 0.5


def test_baseline_for_other_features_is_replaced_and_says_so_once(tmp_path, capsys):
    path = tmp_path / "voice_baseline.json"
    first = Reader(cfg(), model=Model(), path=path, clock=lambda: 0.0)
    first.read(voiced(150, 0.1, 4.0), 20.0)
    first.flush()
    capsys.readouterr()
    other = cfg(features=VOICE["acoustic"]["features"][:3])       # a different list of features
    r = Reader(other, model=Model(), path=path)
    out = capsys.readouterr().out
    assert out.count("acoustic baseline") == 1 and r.acoustic.baseline.count == 0 and r.acoustic.baseline.discarded
    again = Reader(cfg(), model=Model(), path=path)               # the same list: kept, nothing said
    assert capsys.readouterr().out == "" and again.acoustic.baseline.count == 1


# ---------------------------------------------------------------- no model: the acoustic reading alone

def fake_row(voiced_share=0.8):
    row = {}
    for f in VOICE["acoustic"]["features"]:
        for col in f["column"].split("*"):
            row[col.strip()] = 1.0
    row["VoicedSegmentsPerSec"], row["MeanVoicedSegmentLengthSec"] = voiced_share, 1.0
    return row


def acoustic_only(monkeypatch, row, **over):
    """A Reader with [voice] model = "" whose openSMILE is replaced by `row` (a dict, or None to fail)."""
    def make(c, rate, path=None, clock=None):
        return Acoustic(c, rate, path, extractor=lambda x: row if row is not None else 1 / 0)
    monkeypatch.setattr(voice_engine, "Acoustic", make)
    return Reader({**cfg(**over), "model": ""})


def test_model_off_reads_acoustic_alone(monkeypatch):
    r = acoustic_only(monkeypatch, fake_row())
    assert r.ready and not r.has_model and r.error == ""
    d = r.read(voiced(150, 0.1), 20.0)
    assert set(d) == {"seconds", "acoustic"}                  # no arousal, valence or conf
    assert d["seconds"] == pytest.approx(3.0) and set(d["acoustic"]["features"]) == set(NAMES)


def test_model_off_gives_nothing_when_the_acoustic_read_gives_nothing(monkeypatch):
    assert acoustic_only(monkeypatch, fake_row(0.0)).read(voiced(150, 0.1), 20.0) is None      # too little voiced speech
    assert acoustic_only(monkeypatch, None).read(voiced(150, 0.1), 20.0) is None               # extraction fails


def test_model_off_and_acoustic_off_is_not_ready():
    r = Reader({**cfg(enabled=False), "model": ""})
    assert not r.ready and r.read(voiced(150, 0.1), 20.0) is None
    assert r.error == ""                                      # nothing wanted is not a fault


def test_missing_model_file_still_reports_its_error_but_acoustic_runs(monkeypatch):
    def make(c, rate, path=None, clock=None):
        return Acoustic(c, rate, path, extractor=lambda x: fake_row())
    monkeypatch.setattr(voice_engine, "Acoustic", make)
    r = Reader({**cfg(), "model": "models/does_not_exist.onnx"})
    assert r.ready and not r.has_model and "no model file" in r.error
    assert "arousal" not in r.read(voiced(150, 0.1), 20.0)


def test_voice_reports_model_false_with_acoustic_only(monkeypatch):
    shell = voice.Voice(VOICE, acoustic_only(monkeypatch, fake_row()), stream_factory=lambda *a: None)
    assert shell.readings()["voice_model"] is False and shell.readings()["voice_acoustic"] == "on"
