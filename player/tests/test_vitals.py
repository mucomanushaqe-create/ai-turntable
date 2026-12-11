"""MR60BHA2 reader. Frames are built by hand from the published layout; no hardware."""
import struct

import common
import vitals


def f32(x):
    return struct.pack("<f", x)


def test_frame_round_trip_and_values():
    fr = vitals.Framer()
    data = (vitals.make_frame(vitals.HEART, f32(72.0)) + vitals.make_frame(vitals.BREATH, f32(15.5))
            + vitals.make_frame(vitals.PRESENT, struct.pack("<H", 1)))
    got = [vitals.parse(t, p) for t, p in fr.feed(data)]
    assert got == [{"heart_bpm": 72.0}, {"breath_bpm": 15.5}, {"present": 1}]


def test_garbage_and_split_frames():
    fr = vitals.Framer()
    frame = vitals.make_frame(vitals.HEART, f32(64.0))
    out = fr.feed(b"\x01\x99\x55junk" + frame[:5]) + fr.feed(frame[5:])
    assert [vitals.parse(t, p) for t, p in out] == [{"heart_bpm": 64.0}]


def test_bad_checksum_is_dropped():
    frame = bytearray(vitals.make_frame(vitals.HEART, f32(64.0)))
    frame[-1] ^= 0xFF
    assert vitals.Framer().feed(bytes(frame)) == []


def test_zero_rate_means_no_reading():
    assert vitals.parse(vitals.HEART, f32(0.0)) is None


class FakeSerial:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def read(self, n):
        return self.chunks.pop(0) if self.chunks else b""

    def close(self):
        pass


def test_vitals_tick_reports_and_forgets_on_absence():
    cfg = dict(common.load_config("demo")["vitals"], port="x", send_hz=1000)
    now = [0.0]
    chunks = [vitals.make_frame(vitals.HEART, f32(80.0)) + vitals.make_frame(vitals.BREATH, f32(18.0)),
              vitals.make_frame(vitals.PRESENT, struct.pack("<H", 0))]
    v = vitals.Vitals(cfg, serial_factory=lambda p, b: FakeSerial(chunks), clock=lambda: now[0])
    assert v.tick() == {"heart_bpm": 80.0, "breath_bpm": 18.0}
    now[0] += 0.01
    assert v.tick() is None                    # nobody there: the old rates are dropped


def test_missing_port_never_raises():
    cfg = dict(common.load_config("demo")["vitals"], port="/nonexistent")
    def boom(p, b):
        raise OSError("no such port")
    v = vitals.Vitals(cfg, serial_factory=boom)
    assert v.tick() is None and v.errors == 1
