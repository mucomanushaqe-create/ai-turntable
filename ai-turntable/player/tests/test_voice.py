import json
import math

import numpy as np
import pytest

import common
import voice
import voice_engine
from voice_engine import Baseline, Reader, Segmenter

CFG = common.load_config("live")["voice"]
# For the few tests that look at the model reading alone (its exact keys, or the files written): acoustic off. test_acoustic.py has the rest.
MODEL_ONLY = {**CFG, "acoustic": {**CFG["acoustic"], "enabled": False}}
RATE = CFG["sample_rate"]
BLOCK = CFG["block"]
QUIET_RMS = 10 ** (-50 / 20)       # the starting floor
LOUD_RMS = 10 ** (-20 / 20)


def tone(seconds, rms, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(round(seconds * RATE)) * rms).astype(np.float32)


def run(seg, parts):
    """Feed parts (arrays) in BLOCK-sized pieces; returns every finished segment."""
    out = []
    for part in parts:
        for i in range(0, len(part), BLOCK):
            out += seg.feed(part[i:i + BLOCK])
    return out


def burst(seconds):
    return [tone(5, QUIET_RMS), tone(seconds, LOUD_RMS, 1), tone(5, QUIET_RMS, 2)]


# ---------------------------------------------------------------- Segmenter

def test_one_burst_gives_one_segment_of_about_its_length():
    out = run(Segmenter(CFG), burst(4.0))
    assert len(out) == 1
    samples, snr = out[0]
    seconds = len(samples) / RATE
    assert samples.dtype == np.float32
    assert 4.0 - CFG["start_seconds"] <= seconds <= 4.0 + CFG["pre_seconds"] + 1.0
    assert snr > CFG["gate_db"]


def test_burst_shorter_than_min_seconds_gives_nothing():
    assert run(Segmenter(CFG), burst(CFG["min_seconds"] - 1.0)) == []


def test_silence_and_steady_noise_give_nothing():
    assert run(Segmenter(CFG), [tone(30, QUIET_RMS), np.zeros(RATE * 5, dtype=np.float32)]) == []


def test_steady_loud_noise_from_the_start_gives_nothing():
    assert run(Segmenter(CFG), [tone(60, 10 ** (-30 / 20))]) == []     # louder than floor_start_db from the first block


def test_long_burst_is_cut_into_pieces_none_longer_than_max():
    out = run(Segmenter(CFG), burst(20.0))
    assert len(out) >= 2
    assert all(len(s) / RATE <= CFG["max_seconds"] + 1e-9 for s, _ in out)
    assert sum(len(s) for s, _ in out) / RATE > 15            # nearly all of the speech is in some piece


def test_memory_is_bounded_on_endless_loud_input():
    seg = Segmenter(CFG)
    cap = (CFG["max_seconds"] + CFG["pre_seconds"] + CFG["start_seconds"]) * RATE + 2 * BLOCK
    run(seg, [tone(2, QUIET_RMS)])
    for i in range(60):
        run(seg, [tone(5, LOUD_RMS, i)])
        held = seg._n + seg._pre_n
        assert held <= cap


def test_feed_accepts_blocks_of_any_size():
    sig = np.concatenate(burst(4.0))
    seg = Segmenter(CFG)
    out = []
    for i in range(0, len(sig), 777):
        out += seg.feed(sig[i:i + 777])
    assert len(out) == 1


def test_garbage_input_never_raises():
    seg = Segmenter(CFG)
    for junk in (None, 5, "x", [1.0, 2.0], np.zeros(10, dtype=np.float64), np.zeros(10, dtype=np.int16),
                 np.full(100, np.nan, dtype=np.float32), np.full(100, np.inf, dtype=np.float32),
                 np.zeros(0, dtype=np.float32), np.zeros((4, 4), dtype=np.float32), object()):
        assert seg.feed(junk) == []
    assert len(run(seg, burst(4.0))) == 1                     # and it still works afterwards


# ---------------------------------------------------------------- Baseline

def feed_many(b, n, arousal=0.5, valence=0.5, spread=0.05, weight=1.0, seed=0):
    rng = np.random.default_rng(seed)
    out = None
    for _ in range(n):
        out = b.update(arousal + rng.normal(0, spread), valence + rng.normal(0, spread), weight)
    return out


def test_first_value_is_neutral_and_trust_is_zero():
    out = Baseline(CFG, None).update(0.9, 0.1, 1.0)
    assert out == {"arousal": 0.5, "valence": 0.5, "trust": 0.0}


def test_higher_and_lower_than_usual():
    b = Baseline(CFG, None)
    feed_many(b, 100)
    up = b.update(0.8, 0.2, 1.0)
    assert up["arousal"] > 0.7 and up["valence"] < 0.3


def test_values_are_clipped_to_0_1():
    b = Baseline(CFG, None)
    feed_many(b, 30)
    hi = b.update(50.0, -50.0, 1.0)
    assert hi["arousal"] == 1.0 and hi["valence"] == 0.0


def test_trust_grows_to_one():
    b = Baseline(CFG, None)
    trusts = [b.update(0.5, 0.5, 1.0)["trust"] for _ in range(CFG["baseline_segments"] + 5)]
    assert trusts == sorted(trusts) and trusts[0] == 0.0
    assert trusts[CFG["baseline_segments"] // 2] == pytest.approx(0.5)
    assert trusts[-1] == 1.0


def test_sd_never_collapses_to_zero():
    b = Baseline(CFG, None)
    feed_many(b, 50, spread=0.0)                              # perfectly constant: variance 0
    out = b.update(0.6, 0.5, 1.0)
    assert math.isfinite(out["arousal"]) and 0.5 < out["arousal"] <= 1.0


def test_low_weight_moves_the_mean_less():
    heavy, light = Baseline(CFG, None), Baseline(CFG, None)
    for b in (heavy, light):
        feed_many(b, 50)
    heavy.update(0.9, 0.5, 1.0)
    light.update(0.9, 0.5, 0.1)
    assert abs(light.mean["arousal"] - 0.5) < abs(heavy.mean["arousal"] - 0.5) / 5


def test_weighted_mean_and_variance_match_numpy():
    rng = np.random.default_rng(3)
    b = Baseline(CFG, None)
    b.update(0.9, 0.9, 0.9)
    xs = rng.normal(0.5, 0.1, 200)
    for x in xs:
        b.update(x, x, 0.3)
    assert abs(b.mean["arousal"] - 0.5) < 0.03 and abs(math.sqrt(b.var["arousal"]) - 0.1) < 0.03
    values, weights = np.concatenate([[0.9], xs]), np.array([0.9] + [0.3] * 200)
    mean = np.average(values, weights=weights)
    var = np.average((values - mean) ** 2, weights=weights)
    assert b.mean["arousal"] == pytest.approx(mean) and b.var["arousal"] == pytest.approx(var)
    assert b.wsum == pytest.approx(weights.sum())


def test_baseline_memory_caps_the_window():
    cfg = {**CFG, "baseline_memory": 50, "baseline_segments": 10}
    b = Baseline(cfg, None)
    feed_many(b, 200, arousal=0.5, spread=0.0)
    feed_many(b, 150, arousal=0.8, spread=0.0)                # three memories later the old value is almost gone
    assert abs(b.mean["arousal"] - 0.8) < 0.02


def test_zero_weight_and_non_finite_input_change_nothing():
    b = Baseline(CFG, None)
    feed_many(b, 20)
    before = (b.count, b.wsum, dict(b.mean), dict(b.var))
    b.update(0.9, 0.9, 0.0)
    out = b.update(float("nan"), 0.5, 1.0)
    assert out["arousal"] == out["valence"] == 0.5
    assert b.update(0.5, 0.5, float("nan"))["trust"] == out["trust"]
    assert before == (b.count, b.wsum, b.mean, b.var)


def test_old_file_without_wsum_starts_fresh(tmp_path):
    path = tmp_path / "b.json"
    path.write_text('{"mean": {"arousal": 0.5, "valence": 0.5}, "var": {"arousal": 0.01, "valence": 0.01}, "count": 300}')
    assert Baseline(CFG, path).count == 0


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "sub" / "b.json"
    a = Baseline(CFG, path, clock=lambda: 0.0)
    feed_many(a, 40, arousal=0.4)
    a.flush()
    b = Baseline(CFG, path)
    assert b.count == a.count == 40 and b.wsum == a.wsum == 40 and b.mean == pytest.approx(a.mean) and b.var == pytest.approx(a.var)
    assert not list(path.parent.glob("*.tmp"))


def test_saves_at_most_every_save_seconds(tmp_path):
    path, now = tmp_path / "b.json", [0.0]
    b = Baseline(CFG, path, clock=lambda: now[0])
    b.update(0.5, 0.5, 1.0)
    assert json.loads(path.read_text())["count"] == 1         # the first one is written at once
    now[0] = CFG["save_seconds"] - 1
    b.update(0.5, 0.5, 1.0)
    assert json.loads(path.read_text())["count"] == 1
    now[0] = CFG["save_seconds"]
    b.update(0.5, 0.5, 1.0)
    assert json.loads(path.read_text())["count"] == 3


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"mean": 1}', '{"mean": {"arousal": "x", "valence": 0}, '
                                  '"var": {"arousal": 0, "valence": 0}, "count": 3}',
                                  '{"mean": {"arousal": 0, "valence": 0}, "var": {"arousal": -1, "valence": 0}, "count": 3}'])
def test_corrupt_file_starts_fresh(tmp_path, text):
    path = tmp_path / "b.json"
    path.write_text(text)
    b = Baseline(CFG, path)
    assert b.count == 0 and b.update(0.3, 0.3, 1.0)["trust"] == 0.0


def test_unwritable_path_is_swallowed(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    Baseline(CFG, blocker / "b.json").update(0.5, 0.5, 1.0)  # parent is a file: every write fails


def test_no_path_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    b = Baseline(CFG, None)
    feed_many(b, 5)
    b.flush()
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- Reader

class Model:
    def __init__(self, out=(0.5, 0.5)):
        self.out, self.calls = out, 0

    def __call__(self, samples):
        self.calls += 1
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def speech(seconds):
    return tone(seconds, 0.1)


def test_reader_fields_and_ranges():
    r = Reader(MODEL_ONLY, model=Model((0.6, 0.4)))
    d = r.read(speech(3.0), 20.0)
    assert set(d) == {"arousal", "valence", "conf", "seconds"}
    assert d["arousal"] == d["valence"] == 0.5 and d["seconds"] == 3.0
    for k in ("arousal", "valence", "conf"):
        assert 0.0 <= d[k] <= 1.0
    assert json.dumps(d)                                      # plain numbers: sendable


def test_conf_formula_and_cold_cap():
    r = Reader(CFG, model=Model())
    d = r.read(speech(CFG["full_seconds"] / 2), CFG["full_snr_db"] / 2)
    assert d["conf"] == pytest.approx(0.5 * 0.5 * CFG["cold_conf"], abs=1e-3)
    best = r.read(speech(CFG["full_seconds"]), CFG["full_snr_db"] * 3)
    assert best["conf"] <= CFG["cold_conf"] + 0.01             # young baseline: about cold_conf at most
    for _ in range(CFG["baseline_segments"]):
        r.read(speech(CFG["full_seconds"]), CFG["full_snr_db"])
    assert r.read(speech(CFG["full_seconds"]), CFG["full_snr_db"])["conf"] == 1.0
    assert r.read(speech(CFG["full_seconds"]), 0.0)["conf"] == 0.0


def test_reader_arousal_is_relative_to_this_person():
    outs = iter([(0.5, 0.5)] * 60 + [(0.9, 0.5)])
    r = Reader(CFG, model=lambda s: next(outs))
    for _ in range(60):
        r.read(speech(3.0), 20.0)
    assert r.read(speech(3.0), 20.0)["arousal"] > 0.9


def test_nan_model_output_gives_none_and_leaves_baseline_alone():
    for bad in ((float("nan"), 0.5), (0.5, float("inf")), (None, 0.5), "x", (1, 2, 3, 4)):
        r = Reader(CFG, model=Model(bad))
        assert r.read(speech(3.0), 20.0) is None
        assert r.baseline.count == 0


def test_model_raising_gives_none_and_counts():
    r = Reader(CFG, model=Model(RuntimeError("boom")))
    assert r.read(speech(3.0), 20.0) is None
    assert r.errors == 1 and "boom" in r.error and r.ready


def test_reader_rejects_bad_samples_and_snr():
    m = Model()
    r = Reader(CFG, model=m)
    for junk in (None, [1.0], np.zeros(10, dtype=np.float64), np.full(10, np.nan, dtype=np.float32)):
        assert r.read(junk, 20.0) is None
    assert r.read(speech(3.0), float("nan")) is None
    assert m.calls <= 1 and r.baseline.count == 0


def test_no_model_file_means_not_ready():
    r = Reader({**MODEL_ONLY, "model": "models/does_not_exist.onnx"})
    assert r.ready is False and r.error and "does_not_exist" in r.error
    assert r.read(speech(3.0), 20.0) is None


# ---------------------------------------------------------------- the shell

class FakeStream:
    def __init__(self, callback):
        self.callback = callback
        self.closed = False

    def start(self):
        pass

    def abort(self):
        pass

    def close(self):
        self.closed = True


class Factory:
    def __init__(self, fail=0):
        self.fail, self.calls, self.streams = fail, 0, []

    def __call__(self, device, rate, channels, blocksize, callback):
        self.calls += 1
        if self.fail:
            self.fail -= 1
            raise OSError("no such card")
        self.streams.append(FakeStream(callback))
        return self.streams[-1]


class FakeReader:
    def __init__(self, ready=True, result=None):
        self.ready, self.error, self.errors, self.flushed = ready, "" if ready else "no model", 0, False
        self.result = result or {"arousal": 0.6, "valence": 0.4, "conf": 0.2, "seconds": 3.0}
        self.heard = []

    def read(self, samples, snr_db):
        self.heard.append((len(samples), snr_db))
        return dict(self.result)

    def flush(self):
        self.flushed = True


def make(reader=None, fail=0):
    clock, factory = [0.0], Factory(fail)
    reader = reader or FakeReader()
    return voice.Voice(CFG, reader, stream_factory=factory, clock=lambda: clock[0]), factory, clock, reader


def deliver(v, factory, clock, signal, step=0.1):
    """Push the signal into the fake stream as int16 blocks, one poll per block, advancing the clock."""
    sent = []
    pcm = (signal * 32768).clip(-32768, 32767).astype(np.int16)
    for i in range(0, len(pcm), BLOCK):
        clock[0] += step
        factory.streams[-1].callback(pcm[i:i + BLOCK].reshape(-1, 1), BLOCK, None, None)
        sent += v.tick()
    return sent


def test_a_segment_produces_exactly_one_voice_dict():
    v, factory, clock, reader = make()
    v.tick()
    sent = deliver(v, factory, clock, np.concatenate(burst(4.0)))
    assert len(sent) == 1 and set(sent[0]) == {"arousal", "valence", "conf", "seconds"}
    assert v.segments == 1 and len(reader.heard) == 1
    r = v.readings()
    assert r["voice_mic"] is True and r["voice_model"] is True and r["voice_segments"] == 1
    assert r["voice_errors"] == 0 and r["voice_error"] == "" and r["voice_seconds"] == 0.0


def two_bursts():
    return np.concatenate([tone(5, QUIET_RMS), tone(4, LOUD_RMS, 1), tone(5, QUIET_RMS, 2), tone(4, LOUD_RMS, 3),
                           tone(5, QUIET_RMS, 4)])


def test_the_rest_window_drops_a_segment_and_counts_it():
    v, factory, clock, reader = make()                        # rest_seconds 2; the fake clock moves 0.01 s per block
    v.tick()
    sent = deliver(v, factory, clock, two_bursts(), step=0.01)
    assert len(sent) == 1 and v.segments == 1 and v.skipped == 1 and len(reader.heard) == 1
    assert v.readings()["voice_skipped"] == 1


def test_one_segment_is_analysed_per_tick():
    v, factory, clock, reader = make()
    v._rest = 0.0                           # no rest: only the one-per-tick limit is left
    v.tick()
    pcm = (two_bursts() * 32768).astype(np.int16)
    for i in range(0, len(pcm), BLOCK):
        factory.streams[-1].callback(pcm[i:i + BLOCK].reshape(-1, 1), BLOCK, None, None)
    clock[0] += 0.1
    assert len(v.tick()) == 1 and len(reader.heard) == 1      # two segments are cut in this tick, one analysed
    assert len(v.tick()) == 1 and len(reader.heard) == 2
    assert v.tick() == [] and v.skipped == 0


def test_reader_returning_none_sends_nothing():
    class Silent(FakeReader):
        def read(self, samples, snr_db):
            return None

    v, factory, clock, _ = make(Silent())
    v.tick()
    assert deliver(v, factory, clock, np.concatenate(burst(4.0))) == [] and v.segments == 1


def test_no_model_never_opens_the_stream(capsys):
    v, factory, clock, _ = make(FakeReader(ready=False))
    for i in range(50):
        clock[0] = i * 10.0
        assert v.tick() == []
    assert factory.calls == 0
    r = v.readings()
    assert r["voice_model"] is False and r["voice_mic"] is False and r["voice_error"] == "no model"
    assert capsys.readouterr().out == ""


def test_stream_errors_retry_after_retry_seconds_and_never_raise():
    v, factory, clock, _ = make(fail=2)
    assert v.tick() == [] and v.errors == 1 and "no such card" in v.last_error
    clock[0] = CFG["retry_seconds"] - 0.1
    assert v.tick() == [] and factory.calls == 1
    clock[0] = CFG["retry_seconds"]
    assert v.tick() == [] and factory.calls == 2 and v.errors == 2
    clock[0] = 2 * CFG["retry_seconds"]
    v.tick()
    assert factory.calls == 3 and v.readings()["voice_errors"] == 2


def test_a_stream_that_goes_silent_is_reopened():
    v, factory, clock, _ = make()
    v.tick()
    clock[0] = CFG["silent_seconds"] + 0.1
    v.tick()
    assert v.errors == 1 and v.last_error == "silent" and factory.streams[0].closed
    clock[0] += CFG["retry_seconds"]
    v.tick()
    assert factory.calls == 2


def test_a_reader_that_raises_does_not_stop_the_shell():
    class Boom(FakeReader):
        def read(self, samples, snr_db):
            raise RuntimeError("x")

    v, factory, clock, _ = make(Boom())
    v.tick()
    assert deliver(v, factory, clock, np.concatenate(burst(4.0))) == [] and v.segments == 1


def test_the_audio_queue_is_bounded():
    v, factory, clock, _ = make()
    v.tick()
    cb = factory.streams[0].callback
    for _ in range(5000):
        cb(np.zeros((BLOCK, 1), dtype=np.int16), BLOCK, None, None)
    assert len(v._queue) <= math.ceil(CFG["queue_seconds"] * RATE / BLOCK)
    cb(None, 0, None, None)                                   # a broken callback argument never raises
    assert v.callback_errors == 1


def test_quiet_log_when_the_card_flaps(capsys):
    v, factory, clock, _ = make(fail=1000)
    for i in range(200):
        clock[0] = i * CFG["retry_seconds"]
        v.tick()
    assert len(capsys.readouterr().out.splitlines()) <= 1 + 200 * CFG["retry_seconds"] / v.QUIET + 1


# ---------------------------------------------------------------- privacy

def test_nothing_but_the_baseline_is_written(tmp_path, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("the engine opened a socket")

    before = {p for p in common.ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".venv" not in p.parts}
    base = tmp_path / "data" / "voice_baseline.json"
    reader = Reader(MODEL_ONLY, model=Model((0.6, 0.4)), path=base, clock=lambda: 0.0)
    v, factory, clock, _ = make(reader)
    monkeypatch.setattr("socket.socket", no_network)          # the engine and the shell have no Bus: no network at all
    v.tick()
    for i in range(3):
        assert len(deliver(v, factory, clock, np.concatenate(burst(4.0)), step=1.0)) == 1
    v.close()
    after = {p for p in common.ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".venv" not in p.parts}
    assert after == before                                    # nothing new under the project
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["voice_baseline.json"]
    data = json.loads(base.read_text())
    assert set(data) == {"mean", "var", "count", "wsum"} and data["count"] == 3
    assert max(len(json.dumps(v)) for v in data.values()) < 200   # a few numbers, no sample arrays
    assert not any(isinstance(x, list) for x in data.values())


def test_third_model_output_is_dominance_against_its_own_baseline():
    """A model giving (arousal, valence, dominance) adds `dominance`, relative to this person."""
    outs = iter([(0.5, 0.5, 0.5)] * 60 + [(0.5, 0.5, 0.9)])
    r = Reader(CFG, model=lambda s: next(outs))
    for _ in range(60):
        d = r.read(speech(3.0), 20.0)
    assert abs(d["dominance"] - 0.5) < 0.05
    assert r.read(speech(3.0), 20.0)["dominance"] > 0.9


def test_two_output_model_gives_no_dominance():
    r = Reader(CFG, model=lambda s: (0.5, 0.5))
    assert "dominance" not in r.read(speech(3.0), 20.0)
