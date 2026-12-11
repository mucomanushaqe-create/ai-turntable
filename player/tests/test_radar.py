import builtins
import struct

import pytest

import radar
from radar import Framer, Port, parse_ld2410c, parse_ld2450

CFG = {"baud": 256000, "retry_seconds": 3.0, "silent_seconds": 2.0}

VEC_2450 = bytes.fromhex("AA FF 03 00 0E 03 B1 86 10 00 40 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 55 CC")
VEC_2410 = bytes.fromhex("F4 F3 F2 F1 0D 00 02 AA 02 51 00 00 00 00 3B 00 00 55 00 F8 F7 F6 F5")


def raw(v):
    """Encode a signed value with the LD2450 sign rule."""
    return struct.pack("<H", 0x8000 + v if v >= 0 else -v)


def target(x, y, speed, res=360):
    return raw(x) + raw(y) + raw(speed) + struct.pack("<H", res)


def f2450(*targets):
    slots = list(targets) + [bytes(8)] * (3 - len(targets))
    return b"\xAA\xFF\x03\x00" + b"".join(slots) + b"\x55\xCC"


def f2410(state=2, move=81, me=0, still=0, se=59, detect=0, eng=b""):
    body = b"\x01" if eng else b"\x02"
    body += b"\xAA" + struct.pack("<BHBHBH", state, move, me, still, se, detect) + eng + b"\x55\x00"
    return b"\xF4\xF3\xF2\xF1" + struct.pack("<H", len(body)) + body + b"\xF8\xF7\xF6\xF5"


# ---------------------------------------------------------------- parsers

def test_ld2450_manufacturer_vector():
    assert parse_ld2450(VEC_2450) == [{"x": -782, "y": 1713, "speed": -16, "res": 320}]


def test_ld2410c_manufacturer_vector():
    assert parse_ld2410c(VEC_2410) == {"state": 2, "move_cm": 81, "move_energy": 0,
                                       "still_cm": 0, "still_energy": 59, "detect_cm": 0}


def test_ld2450_sign_rule():
    got = parse_ld2450(f2450(target(500, 1000, 20), target(-500, -1000, -20)))
    assert [(t["x"], t["y"], t["speed"]) for t in got] == [(500, 1000, 20), (-500, -1000, -20)]


def test_ld2450_sign_rule_literal_hex():
    def frame(t):
        return bytes.fromhex("AA FF 03 00") + bytes.fromhex(t) + bytes(16) + bytes.fromhex("55 CC")
    # x 0E 83 -> +782, y B1 06 -> -1713, speed 10 80 -> +16, resolution 40 01 -> 320
    assert parse_ld2450(frame("0E 83 B1 06 10 80 40 01")) == [{"x": 782, "y": -1713, "speed": 16, "res": 320}]


def test_ld2450_target_bytes_look_like_header_and_tail():
    # the marker bytes sit inside target 1: y = AA FF 03 00 is too odd, so use speed/res and slot 2
    body = bytes.fromhex("01 80 02 80 AA FF 03 00") + bytes.fromhex("55 CC 00 00 00 00 00 00") + bytes(8)
    frame = bytes.fromhex("AA FF 03 00") + body + bytes.fromhex("55 CC")
    assert len(frame) == 30
    got = parse_ld2450(frame)
    assert got[0]["x"] == 1 and got[0]["y"] == 2 and len(got) == 2
    assert Framer("ld2450").feed(frame) == [frame]
    fr, out = Framer("ld2450"), []
    for b in frame:
        out += fr.feed(bytes([b]))
    assert out == [frame]


def test_ld2450_three_targets_and_empty_slot_dropped():
    got = parse_ld2450(f2450(target(1, 2, 3), bytes(8), target(-4, 5, -6)))
    assert [(t["x"], t["y"], t["speed"]) for t in got] == [(1, 2, 3), (-4, 5, -6)]
    assert len(parse_ld2450(f2450(target(1, 1, 1), target(2, 2, 2), target(3, 3, 3)))) == 3


def test_ld2450_all_empty():
    assert parse_ld2450(f2450()) == []


def test_parsers_reject_junk():
    assert parse_ld2450(b"junk") == []
    assert parse_ld2410c(b"junk") is None
    assert parse_ld2410c(VEC_2410[:-1]) is None


# ---------------------------------------------------------------- framer

def test_framer_one_byte_at_a_time():
    for kind, frame in (("ld2450", VEC_2450), ("ld2410c", VEC_2410)):
        fr, out = Framer(kind), []
        for b in frame * 3:
            out += fr.feed(bytes([b]))
        assert out == [frame] * 3


def test_framer_garbage_before_and_between():
    fr = Framer("ld2450")
    out = fr.feed(b"\x01\x02\xAA\x03" + VEC_2450 + b"\xFF" * 7 + VEC_2450 + b"\x55")
    assert out == [VEC_2450, VEC_2450]
    assert fr.discarded > 0


def test_framer_truncated_frame_then_good_one():
    for kind, frame in (("ld2450", VEC_2450), ("ld2410c", VEC_2410)):
        fr = Framer(kind)
        assert fr.feed(frame[:-6] + frame) == [frame]


def test_framer_false_header_inside_garbage():
    fr = Framer("ld2450")
    junk = b"\xAA\xFF\x03\x00" + b"\x11" * 10
    assert fr.feed(junk + VEC_2450) == [VEC_2450]
    fr = Framer("ld2410c")
    assert fr.feed(b"\xF4\xF3\xF2\xF1\x0D\x00" + b"\x00" * 3 + VEC_2410) == [VEC_2410]


@pytest.mark.parametrize("kind", radar.KINDS)
def test_framer_buffer_bounded(kind):
    fr = Framer(kind)
    head = b"\xAA\xFF\x03\x00" if kind == "ld2450" else b"\xF4\xF3\xF2\xF1\xFF\xFF"
    for _ in range(1024):
        fr.feed(bytes(range(256)) * 4)
        fr.feed(head * 100)
        assert len(fr._buf) < 128
    assert fr.feed(VEC_2450 if kind == "ld2450" else VEC_2410)


def test_ld2410c_absurd_length_does_not_stall():
    fr = Framer("ld2410c")
    bad = b"\xF4\xF3\xF2\xF1\xFF\xFF"
    assert fr.feed(bad) == []
    assert fr.feed(VEC_2410) == [VEC_2410]


def test_ld2410c_engineering_frame():
    eng = f2410(state=3, move=120, me=40, still=200, se=30, detect=250, eng=bytes(range(22)))
    assert struct.unpack_from("<H", eng, 4)[0] == 0x23
    fr = Framer("ld2410c")
    assert fr.feed(eng[:10]) == []
    assert fr.feed(eng[10:]) == [eng]
    assert parse_ld2410c(eng) == {"state": 3, "move_cm": 120, "move_energy": 40,
                                  "still_cm": 200, "still_energy": 30, "detect_cm": 250}


# ---------------------------------------------------------------- port

class FakeSerial:
    def __init__(self, chunks=()):
        self.chunks = list(chunks)
        self.closed = False

    def read(self, n):
        if not self.chunks:
            return b""
        item = self.chunks.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


@pytest.fixture
def clock(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(radar.time, "monotonic", lambda: t[0])
    return t


def test_port_reads_frames(clock):
    p = Port("X", "ld2450", CFG, lambda port, baud: FakeSerial([VEC_2450 + VEC_2450]))
    assert p.poll() == [[{"x": -782, "y": 1713, "speed": -16, "res": 320}]] * 2
    p = Port("X", "ld2410c", CFG, lambda port, baud: FakeSerial([VEC_2410]))
    assert p.poll()[0]["still_energy"] == 59


def test_port_factory_raises_and_retries_later(clock):
    calls = []

    def factory(port, baud):
        calls.append(clock[0])
        raise OSError("no such port")

    p = Port("X", "ld2450", CFG, factory)
    assert p.poll() == []
    assert p.errors == 1 and "no such port" in p.last_error
    clock[0] += 2.9
    assert p.poll() == [] and len(calls) == 1
    clock[0] += 0.2
    assert p.poll() == [] and len(calls) == 2
    assert p.errors == 2 and not p.online


def test_port_read_error_closes_and_reopens(clock):
    sers = [FakeSerial([VEC_2450, OSError("unplugged")]), FakeSerial([VEC_2450])]
    p = Port("X", "ld2450", CFG, lambda port, baud: sers.pop(0))
    first = p.poll()
    assert len(first) == 1
    ser0 = p._ser
    assert p.poll() == []                    # the read raises
    assert ser0.closed
    assert p.errors == 1
    clock[0] += 1
    assert p.poll() == []                    # still waiting to retry
    clock[0] += 3
    assert len(p.poll()) == 1                # reopened, working again


def test_port_online_and_silent(clock):
    p = Port("X", "ld2450", CFG, lambda port, baud: FakeSerial([VEC_2450]))
    assert not p.online
    p.poll()
    assert p.online
    clock[0] += 1.9
    assert p.online
    clock[0] += 0.2
    assert not p.online


def test_port_without_pyserial(clock, monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "serial":
            raise ImportError("No module named 'serial'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    p = Port("X", "ld2450", CFG)
    assert p.poll() == []
    assert p.errors == 1 and "ImportError" in p.last_error
    p.close()


def test_port_silent_is_reopened_and_recovers(clock):
    opens = []

    def factory(port, baud):
        opens.append(clock[0])
        return FakeSerial([] if len(opens) == 1 else [VEC_2450])

    p = Port("X", "ld2450", CFG, factory)
    assert p.poll() == [] and len(opens) == 1
    first = p._ser
    clock[0] += 2.1
    assert p.poll() == []
    assert first.closed and p.errors == 1 and p.last_error == "TimeoutError: silent"
    clock[0] += 2.9
    assert p.poll() == [] and len(opens) == 1    # retry_seconds not over yet
    clock[0] += 0.2
    assert len(p.poll()) == 1 and len(opens) == 2
    assert p.online
