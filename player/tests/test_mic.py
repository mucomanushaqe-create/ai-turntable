import math
import random

import numpy as np
import pytest

import mic
from mic import Level, Mic

LEVEL = {"min_db": -90.0, "floor_start_db": -50.0, "attack_tau": 0.3, "release_tau": 1.5,
         "floor_fall_tau": 2.0, "floor_rise_tau": 120.0, "margin_db": 3.0, "span_db": 25.0}
CFG = {**LEVEL, "device": "X", "sample_rate": 16000, "channels": 6, "channel": 0, "block": 1600,
       "retry_seconds": 5.0, "silent_seconds": 2.0}
BLOCK_S = 0.1


def ms(db):
    return 10 ** (db / 10)


def run(level, db, seconds, dt=BLOCK_S):
    value = level.value
    for _ in range(round(seconds / dt)):
        value = level.feed(ms(db), dt)
    return value


# ---------------------------------------------------------------- Level

def test_silence_stays_zero():
    lv = Level(LEVEL)
    assert run(lv, -90, 60) == 0.0
    assert run(Level(LEVEL), -50, 60) == 0.0    # a steady room at the starting floor is not "loud" either


def test_step_up_and_back_down():
    lv = Level(LEVEL)
    run(lv, -50, 20)
    final = (20 - LEVEL["margin_db"]) / LEVEL["span_db"]       # +20 dB over the floor
    assert run(lv, -30, 4 * LEVEL["attack_tau"]) > 0.9 * final
    assert run(lv, -30, 5) == pytest.approx(final, abs=0.08)
    assert run(lv, -50, 8) == 0.0


def test_value_is_monotonic_in_level():
    values = []
    for db in range(-90, 1, 5):
        lv = Level(LEVEL)
        values.append(run(lv, db, 3))
    assert values == sorted(values) and values[0] == 0.0 and values[-1] > 0.9


def test_steady_loud_is_absorbed_in_minutes():
    lv = Level(LEVEL)
    run(lv, -50, 30)
    assert run(lv, -30, 10) > 0.3                       # +20 dB is still plainly loud after 10 s
    seconds = 10
    while lv.value >= 0.1 and seconds < 3600:
        run(lv, -30, 1)
        seconds += 1
    print("steady +20 dB below 0.1 after", seconds, "s")
    assert seconds <= 360


def test_floor_follows_the_room_down():
    lv = Level(LEVEL)
    run(lv, -70, 20)
    assert lv.floor_db < -68
    assert run(lv, -50, 3) > 0.5            # and the old room level now counts as loud


@pytest.mark.parametrize("gap", [1, 2, 5])
def test_digital_zero_dropout_in_steady_ambient(gap):
    lv = Level(LEVEL)
    run(lv, -50, 60)
    seen = []
    for _ in range(round(gap / BLOCK_S)):
        seen.append(lv.feed(0.0, BLOCK_S))
    after = run(lv, -50, 5)
    print("dropout", gap, "s: value during", max(seen), "after", after, "floor", round(lv.floor_db, 2))
    assert max(seen) == 0.0 and after == 0.0 and lv.floor_db == pytest.approx(-50, abs=0.01)


def test_bursty_speech_stays_readable():
    rnd = random.Random(1234)
    lv = Level(LEVEL)
    run(lv, -50, 30)
    values = []
    t = 0.0
    while t < 300:
        burst = rnd.uniform(1.0, 3.0)
        pause = rnd.choice([0.3, 0.6])
        for db, length in ((-25, burst), (-50, pause)):
            for _ in range(round(length / BLOCK_S)):
                values.append(lv.feed(ms(db), BLOCK_S))
        t += burst + pause
    last = values[-1000:]                               # the final 100 s
    average = sum(last) / len(last)
    print("speech average over the final 100 s:", round(average, 3), "floor", round(lv.floor_db, 1))
    assert average > 0.4


def test_wrong_floor_start_settles():
    lv = Level(LEVEL)                                   # floor_start_db is -50; the room is really -35
    run(lv, -35, 300)
    assert lv.value == 0.0


def test_floor_never_below_min_db():
    lv = Level(LEVEL)
    run(lv, -90, 600)
    assert lv.floor_db >= LEVEL["min_db"]


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, -1e-9, math.nan, math.inf, -math.inf, 10 ** 400, True, None, "x"])
def test_unusable_blocks_are_skipped(bad):
    lv = Level(LEVEL)
    run(lv, -40, 5)
    before = (lv.value, lv.db, lv.floor_db)
    for _ in range(50):
        assert lv.feed(bad, BLOCK_S) == before[0]
    assert (lv.value, lv.db, lv.floor_db) == before


@pytest.mark.parametrize("v", [1e-300, 7.0])
def test_extreme_blocks_stay_in_range(v):
    lv = Level(LEVEL)
    for _ in range(50):
        assert 0.0 <= lv.feed(v, BLOCK_S) <= 1.0


def test_span_zero_gives_zero_not_an_error():
    lv = Level({**LEVEL, "span_db": 0.0})
    assert run(lv, -10, 5) == 0.0


@pytest.mark.parametrize("dt", [0, -0.1, True, None, math.nan, math.inf, -math.inf])
def test_bad_dt_is_ignored(dt):
    lv = Level(LEVEL)
    run(lv, -30, 2)
    before = (lv.value, lv.db, lv.floor_db)
    assert lv.feed(ms(-10), dt) == before[0]
    assert (lv.value, lv.db, lv.floor_db) == before


def test_deterministic():
    inputs = [(ms(-50 + (i * 7) % 40), 0.05 + (i % 3) * 0.05) for i in range(500)]
    a, b = Level(LEVEL), Level(LEVEL)
    assert [a.feed(*x) for x in inputs] == [b.feed(*x) for x in inputs]


def test_zero_tau_does_not_divide_by_zero():
    lv = Level({**LEVEL, "attack_tau": 0.0, "release_tau": 0.0, "floor_fall_tau": 0.0, "floor_rise_tau": 0.0})
    assert lv.feed(ms(-10), 0.1) == 0.0         # everything snaps at once: the floor is the block itself
    assert lv.db == pytest.approx(-10) and lv.floor_db == pytest.approx(-10)


# ---------------------------------------------------------------- Mic

class FakeStream:
    def __init__(self, callback):
        self.callback = callback
        self.started = self.closed = False

    def start(self):
        self.started = True

    def abort(self):
        pass

    def close(self):
        self.closed = True


class Factory:
    def __init__(self, fail=0):
        self.fail, self.calls, self.streams = fail, [], []

    def __call__(self, device, samplerate, channels, blocksize, callback):
        self.calls.append((device, samplerate, channels, blocksize))
        if self.fail:
            self.fail -= 1
            raise OSError("no such card")
        self.streams.append(FakeStream(callback))
        return self.streams[-1]


def block(*amps, frames=1600, channels=6):
    """int16 block where channel i holds a constant amplitude."""
    data = np.zeros((frames, channels), dtype=np.int16)
    for i, a in enumerate(amps):
        data[:, i] = a
    return data


def deliver(m, stream, data, clock, now):
    clock[0] = now
    stream.callback(data, len(data), None, None)
    return m.poll()


def make(fail=0, **over):
    clock = [0.0]
    factory = Factory(fail)
    return Mic({**CFG, **over}, stream_factory=factory, clock=lambda: clock[0]), factory, clock


def test_failing_factory_retries_only_after_retry_seconds():
    m, factory, clock = make(fail=2)
    assert m.poll() is None and m.errors == 1 and "no such card" in m.last_error
    clock[0] = 4.9
    assert m.poll() is None and len(factory.calls) == 1
    clock[0] = 5.0
    assert m.poll() is None and len(factory.calls) == 2 and m.errors == 2
    clock[0] = 9.9
    m.poll()
    assert len(factory.calls) == 2
    clock[0] = 10.0
    m.poll()
    assert len(factory.calls) == 3 and factory.streams[0].started and m.errors == 2
    assert factory.calls[0] == ("X", 16000, 6, 1600)


def test_blocks_give_a_value_and_online():
    m, factory, clock = make()
    assert m.poll() is None and not m.online          # opened, nothing yet
    stream = factory.streams[0]
    value = None
    for i in range(1, 30):
        value = deliver(m, stream, block(3000), clock, i * 0.1)
    assert isinstance(value, float) and value > 0.5 and m.online
    r = m.readings()
    assert r["mic"] is True and r["mic_errors"] == 0
    assert set(r) == {"mic", "mic_level", "mic_db", "mic_floor_db", "mic_errors", "mic_overflows", "mic_error"}
    assert r["mic_error"] == "" and r["mic_overflows"] == 0
    assert r["mic_level"] == round(value, 3)


def test_silence_closes_and_reopens_after_retry():
    m, factory, clock = make()
    m.poll()
    first = factory.streams[0]
    assert deliver(m, first, block(3000), clock, 1.0) is not None and m.online
    clock[0] = 3.0                                    # 2.0 s after the last block: still on the edge
    assert m.poll() is not None
    clock[0] = 3.1
    assert m.poll() is None and not m.online
    assert first.closed and m.errors == 1 and m.last_error == "silent"
    assert m.readings()["mic"] is False
    clock[0] = 8.0
    assert m.poll() is None and len(factory.calls) == 1       # 3.1 + 5.0 = 8.1: not yet
    clock[0] = 8.1
    m.poll()
    assert len(factory.calls) == 2
    assert deliver(m, factory.streams[1], block(3000), clock, 8.2) is not None and m.online


def test_nothing_is_fed_across_the_gap():
    m, factory, clock = make()
    m.poll()
    old = factory.streams[0]
    deliver(m, old, block(3000), clock, 1.0)
    clock[0] = 4.0
    assert m.poll() is None and m.last_error == "silent"
    before = m.level.db
    old.callback(block(30000), 1600, None, None)                    # a straggler from the dead stream
    clock[0] = 9.5
    m.poll()
    assert len(factory.calls) == 2 and len(m._blocks) == 0 and m.level.db == before


def test_the_configured_channel_is_the_one_measured():
    for channel in (0, 2, 5):
        m, factory, clock = make(channel=channel)
        m.poll()
        amps = [0] * 6
        amps[channel] = 8192                              # -12 dBFS; every other channel is silent
        factory.streams[0].callback(block(*amps), 1600, None, None)
        (mean_square, frames), = m._blocks
        assert mean_square == pytest.approx(0.25 ** 2) and frames == 1600
    m, factory, clock = make(channel=1)
    m.poll()
    factory.streams[0].callback(block(8192, 0), 1600, None, None)
    assert m._blocks[0][0] == 0.0


def test_channel_beyond_the_opened_ones_is_clamped():
    m, factory, clock = make(channel=9, channels=2)
    m.poll()
    factory.streams[0].callback(block(0, 8192, channels=2), 1600, None, None)
    assert m._blocks[0][0] == pytest.approx(0.25 ** 2)


def test_callback_never_raises_on_garbage():
    m, factory, clock = make()
    m.poll()
    cb = factory.streams[0].callback
    for junk in (None, "abc", 5, np.zeros(10, dtype=np.int16), np.zeros((4, 1), dtype=np.int16), [[1, 2]]):
        cb(junk, 4, None, None)
    assert m.callback_errors >= 5
    assert m.readings()["mic_errors"] == m.errors + m.callback_errors


def test_no_samples_are_kept():
    m, factory, clock = make()
    m.poll()
    cb = factory.streams[0].callback
    for _ in range(200):                                  # more than the deque holds
        cb(block(1000, 2000, 3000), 1600, None, None)
    assert 0 < len(m._blocks) <= 64
    assert all(type(item) is tuple and len(item) == 2 and type(item[0]) is float and type(item[1]) is int
               for item in m._blocks)
    for name, value in vars(m).items():
        assert not isinstance(value, np.ndarray), name
    m.poll()
    assert len(m._blocks) == 0


def test_start_failure_counts_and_closes():
    class Bad(FakeStream):
        def start(self):
            raise OSError("busy")
    m = Mic(CFG, stream_factory=lambda d, r, c, b, cb: Bad(cb), clock=lambda: 0.0)
    assert m.poll() is None and m.errors == 1 and "busy" in m.last_error


def test_close_is_safe_anywhere():
    m, factory, clock = make()
    m.close()                                             # never opened
    m.poll()
    m.close()
    m.close()
    assert factory.streams[0].closed and m.poll() is None and not m.online
    assert m.readings()["mic"] is False


def test_without_sounddevice_the_mic_says_why(monkeypatch):
    monkeypatch.setattr(mic, "sd", None)
    monkeypatch.setattr(mic, "IMPORT_ERROR", "sounddevice is unavailable (test)")
    clock = [0.0]
    m = Mic(CFG, clock=lambda: clock[0])
    assert m.poll() is None and m.errors == 1 and not m.online
    assert "sounddevice is unavailable" in m.last_error and m.readings()["mic_error"] == m.last_error
    clock[0] = 6.0
    assert m.poll() is None and m.errors == 2
    m.close()


def test_input_overflows_are_counted():
    class Status:
        input_overflow = True
    m, factory, clock = make()
    m.poll()
    cb = factory.streams[0].callback
    cb(block(100), 1600, None, Status())
    cb(block(100), 1600, None, None)
    cb(block(100), 1600, None, 0)
    assert m.overflows == 1 and m.readings()["mic_overflows"] == 1 and m.callback_errors == 0


class FakeSd:
    """A stand-in for the sounddevice module."""

    def __init__(self, terminate_fails=False, initialize_fails=False):
        self.calls, self.streams = [], []
        self.terminate_fails, self.initialize_fails = terminate_fails, initialize_fails

    def _terminate(self):
        self.calls.append("terminate")
        if self.terminate_fails:
            raise RuntimeError("terminate failed")

    def _initialize(self):
        self.calls.append("initialize")
        if self.initialize_fails:
            raise RuntimeError("initialize failed")

    def InputStream(self, **kw):
        self.streams.append(FakeStream(kw["callback"]))
        return self.streams[-1]


@pytest.mark.parametrize("terminate_fails,initialize_fails", [(False, False), (True, False), (False, True)])
def test_portaudio_is_reinitialised_before_a_retry_not_before_the_first_open(monkeypatch, terminate_fails, initialize_fails):
    fake = FakeSd(terminate_fails, initialize_fails)
    monkeypatch.setattr(mic, "sd", fake)
    clock = [0.0]
    m = Mic(CFG, clock=lambda: clock[0])
    m.poll()
    assert fake.calls == [] and len(fake.streams) == 1          # first open: plain
    deliver(m, fake.streams[0], block(3000), clock, 1.0)
    clock[0] = 4.0
    assert m.poll() is None and m.last_error == "silent"
    clock[0] = 9.5
    m.poll()
    assert fake.calls == ["terminate", "initialize"]           # both tried, even when the first failed
    assert len(fake.streams) == 2 and fake.streams[1].started
