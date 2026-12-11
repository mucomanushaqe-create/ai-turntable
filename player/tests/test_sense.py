import pytest

import sense

CFG = {"baud": 256000, "retry_seconds": 3.0, "silent_seconds": 2.0, "merge_m": 0.5, "units": []}
PRES = {"name": "p", "kind": "ld2410c"}


def u2450(**over):
    return {"name": "r", "kind": "ld2450", **over}


def combine(units, latest, online=None):
    online = {u["name"] for u in units} if online is None else online
    return sense.combine(units, latest, online, CFG)


def test_none_online_gives_none():
    assert combine([PRES], {"p": {"state": 1}}, online=set()) is None
    assert combine([], {}) is None


@pytest.mark.parametrize("state,present", [(0, 0), (1, 1), (2, 1), (3, 1)])
def test_ld2410c_state(state, present):
    out = combine([PRES], {"p": {"state": state, "move_cm": 80, "still_cm": 80, "detect_cm": 80}})
    assert out == {"present": present, "people": [], "online": ["p"]}


def test_ld2410c_stale_distances_ignored():
    assert combine([PRES], {"p": {"state": 0, "move_cm": 300, "still_cm": 300, "detect_cm": 300}})["present"] == 0


def test_ld2450_no_target_is_absent():
    out = combine([u2450()], {"r": []})
    assert out["present"] == 0 and out["people"] == []


@pytest.mark.parametrize("facing,expected", [
    (0, [1.0 + 0.5, 2.0 + 1.0]),      # forward +y, right +x
    (90, [1.0 + 1.0, 2.0 - 0.5]),     # forward +x, right -y
    (180, [1.0 - 0.5, 2.0 - 1.0]),
    (270, [1.0 - 1.0, 2.0 + 0.5]),
])
def test_ld2450_body_coordinates(facing, expected):
    unit = u2450(x=1000, y=2000, facing=facing)
    out = combine([unit], {"r": [{"x": 500, "y": 1000}]})
    assert out["present"] == 1
    assert out["people"] == [pytest.approx(expected, abs=0.005)]


def test_ld2450_flip_x_and_defaults():
    assert combine([u2450()], {"r": [{"x": 300, "y": 1200}]})["people"] == [[0.3, 1.2]]
    assert combine([u2450(flip_x=True)], {"r": [{"x": 300, "y": 1200}]})["people"] == [[-0.3, 1.2]]


def test_offline_unit_reading_is_ignored():
    units = [PRES, u2450()]
    latest = {"p": {"state": 2}, "r": [{"x": 0, "y": 1000}]}
    out = combine(units, latest, online={"p"})
    assert out == {"present": 1, "people": [], "online": ["p"]}
    out = combine(units, latest, online={"r"})
    assert out["people"] == [[0.0, 1.0]] and out["online"] == ["r"]


def test_people_within_merge_distance_become_one():
    units = [u2450(name="a"), u2450(name="b")]
    latest = {"a": [{"x": 0, "y": 1000}, {"x": 1000, "y": 1000}], "b": [{"x": 200, "y": 1000}]}
    out = combine(units, latest)
    assert out["people"] == [[0.0, 1.0], [1.0, 1.0]]      # first kept; 0.2 m away merged


def test_ld2410c_says_nobody_but_ld2450_sees_someone():
    out = combine([PRES, u2450()], {"p": {"state": 0}, "r": [{"x": 0, "y": 800}]})
    assert out["present"] == 1 and out["online"] == ["p", "r"]


# ---------------------------------------------------------------- the loop step

def failing_serial(port, baud):
    raise OSError("no such port")


def test_unit_whose_port_never_opens_does_not_stop_the_loop(capsys):
    import radar
    cfg = {"radar": {**CFG, "units": [
        {"name": "dead", "kind": "ld2410c", "port": "/dev/nope"},
        {"name": "bad"},                                        # no kind, no port
        {"name": "odd", "kind": "lidar", "port": "x"},          # unknown kind
    ]}}
    radars = sense.Radars(cfg, port_factory=lambda p, k, c: radar.Port(p, k, c, serial_factory=failing_serial))
    assert list(radars.ports) == ["dead"]
    for _ in range(3):
        assert radars.tick() is None
    assert radars.readings() == {"radar": {"dead": False}, "radar_errors": 1}
    assert capsys.readouterr().out.count("skipped") == 2
    radars.close()


def test_no_units_behaves_as_before():
    radars = sense.Radars({"radar": CFG})
    assert radars.tick() is None and radars.readings() == {}


class Fake:
    kind = "ld2410c"

    def __init__(self):
        self.up, self.readings, self.errors, self.last_error = True, [{"state": 1}], 0, ""

    def poll(self):
        return self.readings if self.up else []

    @property
    def online(self):
        return self.up

    def close(self):
        pass


def one_unit(fake, clock=None):
    cfg = {"radar": {**CFG, "units": [{"name": "p", "kind": "ld2410c", "port": "x"}]}}
    return sense.Radars(cfg, port_factory=lambda p, k, c: fake, **({"clock": clock} if clock else {}))


def test_online_and_offline_are_printed_once(capsys):
    fake = Fake()
    fake.last_error = "OSError: gone"
    now = [0.0]
    radars = one_unit(fake, clock=lambda: now[0])
    assert radars.tick()["present"] == 1
    radars.tick()
    now[0] = 100.0
    fake.up = False
    assert radars.tick() is None
    radars.tick()
    out = capsys.readouterr().out
    assert out.count("online") == 1 and out.count("offline (OSError: gone)") == 1


def test_offline_unit_drops_its_reading():
    fake = Fake()
    radars = one_unit(fake)
    assert radars.tick()["present"] == 1
    fake.up = False
    radars.tick()
    assert "p" not in radars.latest
    fake.up, fake.readings = True, []       # back online, no new frame yet: the old state=1 must not return
    assert radars.tick()["present"] == 0


def lines_after(capsys):
    return capsys.readouterr().out.splitlines()


def test_log_never_ends_on_a_stale_state(capsys):
    now = [-100.0]
    fake = Fake()
    radars = one_unit(fake, clock=lambda: now[0])
    radars.tick()
    assert "online" in lines_after(capsys)[0]
    now[0] = 0.0
    fake.up = False
    radars.tick()
    assert len(lines_after(capsys)) == 1            # offline at t=0 is printed
    now[0], fake.up = 34.0, True
    radars.tick()
    assert lines_after(capsys) == []                # back at t=34: held by the limit
    now[0] = 59.0
    radars.tick()
    assert lines_after(capsys) == []
    now[0] = 60.0
    radars.tick()
    assert lines_after(capsys) == ["sense: radar p online"]
    radars.tick()
    assert lines_after(capsys) == []                # said once, not again


def test_flap_back_before_the_minute_prints_nothing(capsys):
    now = [-100.0]
    fake = Fake()
    radars = one_unit(fake, clock=lambda: now[0])
    radars.tick()
    now[0], fake.up = 0.0, False
    radars.tick()
    lines_after(capsys)
    now[0], fake.up = 34.0, True
    radars.tick()
    now[0], fake.up = 50.0, False
    radars.tick()
    now[0] = 60.0
    radars.tick()
    assert lines_after(capsys) == []                # the last printed line (offline) is still true


def test_never_online_unit_reports_its_error_once_a_minute(capsys):
    now = [0.0]
    fake = Fake()
    fake.up, fake.last_error = False, "OSError: no such port"
    radars = one_unit(fake, clock=lambda: now[0])
    for _ in range(100):
        radars.tick()
        now[0] += 1.0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "no such port" in lines[0]


def test_bad_config_values_skip_the_unit_not_the_program(capsys):
    def make(units):
        return sense.Radars({"radar": {**CFG, "units": units}}, port_factory=lambda p, k, c: Fake())
    base = {"name": "a", "kind": "ld2450", "port": "x"}
    assert list(make([{**base, "facing": "back"}]).ports) == []
    assert list(make([{**base, "x": "abc"}]).ports) == []
    ok = make([{**base, "x": "10", "facing": 90}])
    assert ok.units[0]["x"] == 10.0 and ok.units[0]["facing"] == 90.0
    assert make(None).ports == {} and make("oops").ports == {}
    twice = make([base, {**base, "kind": "ld2410c"}])
    assert list(twice.ports) == ["a"] and twice.units[0]["kind"] == "ld2450"
    assert make([base, "junk", 5]).units[0]["name"] == "a"
    out = capsys.readouterr().out
    assert out.count("skipped") == 5 and out.count("must be a list") == 2


def test_combine_failure_gives_none():
    fake = Fake()
    radars = one_unit(fake)
    radars.latest["p"] = None
    radars.units = None                     # combine will raise
    assert radars.tick() is None


# ---------------------------------------------------------------- the microphone

MIC_CFG = {"mic": {"enabled": True, "send_hz": 5}, "state": {"room_start": 0.2}}


class FakeMic:
    def __init__(self, cfg):
        self.value, self.last_error, self.closed = 0.5, "silent", False

    def poll(self):
        return self.value

    def readings(self):
        return {"mic": self.value is not None}

    def close(self):
        self.closed = True


def make_room(clock):
    """A Room with a fake mic and a fake clock."""
    return sense.Room(MIC_CFG, FakeMic, clock=lambda: clock[0])


def test_mic_sends_at_most_send_hz_and_rounds():
    clock = [0.0]
    room = make_room(clock)
    room.mic.value = 0.123456
    sent = []
    for _ in range(200):                    # 2 s at 100 polls a second
        out = room.tick()
        if out is not None:
            sent.append(out)
        clock[0] += 0.01
    assert len(sent) == 10 and all(s == {"mic": 0.123} for s in sent)


def test_mic_does_not_burst_after_a_stall():
    clock = [0.0]
    room = make_room(clock)
    assert room.tick() is not None
    clock[0] = 30.0
    assert room.tick() is not None
    assert room.tick() is None


def test_mic_offline_sends_room_start_exactly_once(capsys):
    clock = [0.0]
    room = make_room(clock)
    assert room.tick() == {"mic": 0.5}
    room.mic.value = None
    clock[0] = 0.01
    assert room.tick() == {"mic": 0.2}
    for _ in range(20):
        clock[0] += 0.1
        assert room.tick() is None
    out = capsys.readouterr().out
    assert out.count("online") == 1 and out.count("offline (silent)") == 1


def test_mic_never_online_sends_nothing():
    clock = [0.0]
    room = make_room(clock)
    room.mic.value = None
    assert [room.tick() for _ in range(5)] == [None] * 5


def test_mic_flapping_cannot_flood_the_log(capsys):
    clock = [0.0]
    room = make_room(clock)
    for i in range(50):                         # flaps every second for less than a minute
        room.mic.value = 0.5 if i % 2 == 0 else None
        room.tick()
        clock[0] += 1.0
    assert len(capsys.readouterr().out.splitlines()) == 2        # one online, one offline


def test_mic_online_line_is_printed_once_the_minute_is_up(capsys):
    clock = [0.0]
    room = make_room(clock)
    lines = []
    for t, value in [(0.0, 0.5), (10.0, None), (20.0, 0.5)] + [(float(t), 0.5) for t in range(21, 70)]:
        clock[0], room.mic.value = t, value
        room.tick()
        lines += capsys.readouterr().out.splitlines()
    assert lines == ["sense: microphone online", "sense: microphone offline (silent)", "sense: microphone online"]
    assert room._shown is True                  # the log ends on the true state


def test_mic_that_never_comes_online_says_why_once_a_minute(capsys):
    clock = [0.0]
    room = make_room(clock)
    room.mic.value, room.mic.last_error = None, "RuntimeError: sounddevice is unavailable (x)"
    for _ in range(200):
        room.tick()
        clock[0] += 1.0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4 and all(l.startswith("sense: mic not working (RuntimeError") for l in lines)


def test_mic_disabled_makes_no_mic_object():
    def boom(cfg):
        raise AssertionError("must not be built")
    assert sense.make_room({**MIC_CFG, "mic": {**MIC_CFG["mic"], "enabled": False}}, boom) is None
    assert isinstance(sense.make_room(MIC_CFG, FakeMic), sense.Room)


def test_a_mic_that_raises_does_not_stop_sense():
    clock = [0.0]
    room = make_room(clock)
    room.mic.poll = lambda: 1 / 0
    assert room.tick() is None
    room.close()
    assert room.mic.closed


def test_bad_mic_config_cannot_kill_sense(capsys):
    for bad in ({"enabled": True, "send_hz": 0}, {"enabled": True, "send_hz": -5}, {"enabled": True}, {}):
        assert sense.make_room({**MIC_CFG, "mic": bad}, FakeMic) is None
    assert sense.make_room({"state": {}}, FakeMic) is None
    assert sense.make_room({**MIC_CFG, "state": {}}, FakeMic) is None        # no room_start
    assert capsys.readouterr().out.count("microphone skipped") == 6
    assert sense.make_room(MIC_CFG, lambda cfg: 1 / 0) is None               # the mic itself cannot be built
