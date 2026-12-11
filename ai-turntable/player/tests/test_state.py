import json
import math
import time

import pytest

import common
from state import StateEngine


def make(mode, tmp_path, **state_over):
    cfg = common.load_config(mode)
    cfg["state"].update(state_over)
    cfg["state"]["reactions_file"] = str(tmp_path / "reactions.jsonl")
    return cfg, StateEngine(cfg)


def run(engine, seconds, dt=0.1, clock=1_700_000_000.0):
    out = None
    for i in range(round(seconds / dt)):
        out = engine.step(dt, clock + i * dt)
    return out


def rows(tmp_path):
    p = tmp_path / "reactions.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def local_clock(hour):
    t = time.localtime()
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, int(hour), int((hour % 1) * 60), 0, 0, 0, -1))


def test_follows_room_quickly_then_is_guided(tmp_path):
    cfg, e = make("demo", tmp_path, room_start=0.0)
    s = cfg["state"]
    e.set(room=1.0, phase=1.0)
    first = run(e, 3 * s["follow_tau"] + 3 * s["phase_tau"])
    assert first["energy"] > 0.8                      # followed the room
    settled = run(e, 8 * s["guide_tau"])
    goal = s["goal_night"]
    assert settled["energy"] == pytest.approx((1 - s["lead"]) * 1.0 + s["lead"] * goal, abs=0.01)
    assert settled["energy"] < first["energy"]        # then guided down


def test_awake_level_ramps_linearly_to_exact_ends(tmp_path):
    cfg, e = make("live", tmp_path)
    s = cfg["state"]
    e.event(play=1)
    levels = [e.step(1.0, i)["awake_level"] for i in range(int(s["wake_seconds"]))]
    assert levels == pytest.approx([(i + 1) / s["wake_seconds"] for i in range(len(levels))])
    assert run(e, 20)["awake_level"] == 1.0
    e.event(play=1)
    out = run(e, s["sleep_seconds"] + 3)
    assert out["awake"] == 0 and out["awake_level"] == 0.0


def test_play_toggles_awake(tmp_path):
    _, e = make("live", tmp_path)
    assert e.step(0.1, 0)["awake"] == 0
    e.event(play=1)
    assert e.step(0.1, 1)["awake"] == 1
    e.event(play=1)
    assert e.step(0.1, 2)["awake"] == 0


def test_knob_changes_volume_within_range(tmp_path):
    cfg, e = make("live", tmp_path)
    step = cfg["state"]["volume_step"]
    v0 = e.step(0.1, 0)["volume"]
    e.event(knob=2)
    assert e.step(0.1, 1)["volume"] == pytest.approx(v0 + 2 * step)
    e.event(knob=1000)
    assert e.step(0.1, 2)["volume"] == 1.0
    e.event(knob=-1000)
    assert e.step(0.1, 3)["volume"] == 0.0


def test_live_phase_comes_from_the_clock(tmp_path):
    cfg, e = make("live", tmp_path)
    s = cfg["state"]
    mid = (s["day_start_hour"] + s["day_end_hour"]) / 2
    assert e.step(0.0, local_clock(mid))["phase"] == pytest.approx(0.5, abs=0.01)
    _, e2 = make("live", tmp_path)
    assert e2.step(0.0, local_clock(s["day_start_hour"] - 1))["phase"] == 1.0   # outside the day
    _, e3 = make("live", tmp_path)
    assert e3.step(0.0, local_clock(s["day_start_hour"]))["phase"] == pytest.approx(0.0, abs=0.01)


def test_demo_phase_is_compressed_and_wraps(tmp_path):
    cfg, e = make("demo", tmp_path)
    s = cfg["state"]
    e.step(0.0, 0)
    out = run(e, s["day_seconds"] / 2, dt=1.0)
    assert out["phase"] == pytest.approx(0.5, abs=0.05)
    out = run(e, s["day_seconds"] / 2 + s["day_seconds"] * 0.1, dt=1.0)   # past the end, wrapped
    assert out["phase"] < 0.5


def test_phase_override_and_release(tmp_path):
    cfg, e = make("demo", tmp_path)
    e.step(0.0, 0)
    e.set(phase=0.9)
    assert run(e, 10 * cfg["state"]["phase_tau"])["phase"] == pytest.approx(0.9, abs=0.01)
    e.set(phase=None)
    out = run(e, 10 * cfg["state"]["phase_tau"], dt=0.1)
    assert out["phase"] != pytest.approx(0.9, abs=0.01)   # back on the clock (about 0.1 into the day)


def test_reactions_written(tmp_path):
    cfg, e = make("live", tmp_path)
    s = cfg["state"]
    e.step(0.1, 100.0)
    e.event(play=1)                       # lower: no row
    e.step(0.1, 101.0)
    e.event(knob=1)                       # volume_up
    e.step(0.1, 110.0)
    e.event(knob=-1)                      # volume_down
    e.event(play=1)                       # lift
    got = rows(tmp_path)
    assert [r["kind"] for r in got] == ["volume_up", "volume_down", "lift"]
    assert set(got[0]) == {"t", "kind", "energy", "tone", "phase", "presence", "volume", "style"}
    assert got[0]["t"] == 101.0 and got[1]["t"] == 110.0   # from the step clock, not the system clock

    # stay: lowered, left alone for stay_seconds
    e.event(play=1)
    run(e, s["stay_seconds"] + 1, dt=1.0, clock=200.0)
    assert [r["kind"] for r in rows(tmp_path)][-1] == "stay"
    assert [r["kind"] for r in rows(tmp_path)].count("stay") == 1


def test_one_row_per_knob_gesture(tmp_path):
    cfg, e = make("live", tmp_path)
    window = cfg["state"]["knob_gesture_seconds"]
    e.step(0.0, 0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        e.step(0.0, t)
        e.event(knob=1)
    assert len(rows(tmp_path)) == 1
    e.step(0.0, 1.5 + window + 0.5)
    e.event(knob=1)                       # same direction but after the window
    e.step(0.0, 1.5 + window + 0.6)
    e.event(knob=-1)                      # new direction
    assert [r["kind"] for r in rows(tmp_path)] == ["volume_up", "volume_up", "volume_down"]


def test_odd_input_does_not_raise(tmp_path):
    _, e = make("live", tmp_path)
    e.set(room="x", presence=None, phase="noon", awake="yes", volume=float("nan"),
          sparkle=None, acrylic=[1], unknown=3)
    e.set(room=5, presence=-2, volume=9)
    e.event(play="x", knob="up", mic=None, needle=1)
    e.event(knob=float("inf"))
    e.event(knob=True)
    e.event()
    out = e.step(float("nan"), 0.0)
    out = e.step(-1.0, 1.0)
    for key in ("awake_level", "energy", "presence", "phase", "volume", "room"):
        assert 0.0 <= out[key] <= 1.0


def test_unwritable_reactions_file_is_quiet(tmp_path):
    cfg, e = make("live", tmp_path)
    e.reactions_path = tmp_path           # a directory: open() fails
    e.event(knob=1)
    e.step(0.1, 0.0)


# ---------------------------------------------------------------- radar

def radar_run(e, present, seconds, people=None, dt=0.1):
    """Feed one radar message per step, so it never goes stale."""
    out = None
    for _ in range(round(seconds / dt)):
        e.event(radar={"present": present, "people": people or []})
        out = e.step(dt, 1_700_000_000.0)
    return out


def test_default_run_has_presence_exactly_one(tmp_path):
    _, e = make("live", tmp_path)
    for out in (e.step(0.1, 0.0), e.step(0.1, 0.1), run(e, 30)):
        assert out["presence"] == 1.0 and out["people"] == []


def test_radar_absent_then_present_uses_the_two_taus(tmp_path):
    cfg, e = make("live", tmp_path)
    r = cfg["radar"]
    out = radar_run(e, 0, r["presence_fall_tau"])
    assert out["presence"] == pytest.approx(math.exp(-1), abs=0.02)      # fell by one fall tau
    low = out["presence"]
    out = radar_run(e, 1, r["presence_rise_tau"])
    assert out["presence"] == pytest.approx(low + (1 - low) * (1 - math.exp(-1)), abs=0.02)
    assert radar_run(e, 1, 10 * r["presence_rise_tau"])["presence"] > 0.99


def test_radar_silent_returns_to_manual_value_at_once(tmp_path):
    cfg, e = make("live", tmp_path)
    r = cfg["radar"]
    out = radar_run(e, 0, 10 * r["presence_fall_tau"], people=[[0.1, 0.2]])
    assert out["presence"] < 0.2 and out["people"] == [[0.1, 0.2]]
    out = run(e, r["timeout_seconds"] + 0.5)                  # nothing more from the radar
    assert out["people"] == [] and out["presence"] == 1.0     # manual value (presence_start = 1), no smoothing


def test_manual_set_without_radar_is_immediate(tmp_path):
    _, e = make("live", tmp_path)
    e.set(presence=0.0)
    assert e.step(0.1, 0.0)["presence"] == 0.0
    e.set(presence=0.7)
    assert e.step(0.1, 0.1)["presence"] == 0.7


def test_people_passed_through_and_junk_dropped(tmp_path):
    _, e = make("live", tmp_path)
    people = [[0.5, -1.0], [1, 2], [1, 2, 3], [1], "ab", [float("nan"), 0], [0, float("inf")], None, ["a", 1], [True, 0]]
    e.event(radar={"present": 1, "people": people})
    assert e.step(0.1, 0.0)["people"] == [[0.5, -1.0], [1.0, 2.0]]
    e.event(radar={"present": 1, "people": [[i, i] for i in range(40)]})
    assert len(e.step(0.1, 0.1)["people"]) == 16


def test_junk_radar_values_do_not_raise(tmp_path):
    _, e = make("live", tmp_path)
    for junk in (None, [], [1, 2], "x", 5, float("nan"), {}, {"present": "yes"}, {"present": float("nan"), "people": 7},
                 {"people": "ab"}):
        e.event(radar=junk)
    out = e.step(0.1, 0.0)
    assert out["presence"] == 1.0 and out["people"] == []     # none of it counted as a radar message
    e.event(radar={"present": 5})
    e.step(0.1, 0.1)
    assert 0.0 <= e.step(0.1, 0.2)["presence"] <= 1.0


def test_huge_ints_are_junk_not_errors(tmp_path):
    _, e = make("live", tmp_path)
    big = 10 ** 400
    e.event(radar={"present": big})
    e.event(radar={"present": 1, "people": [[big, 0], [0.5, 0.5]]})
    e.set(presence=big)
    e.event(mic=big)
    out = e.step(0.1, 0.0)
    assert out["people"] == [[0.5, 0.5]] and 0.0 <= out["presence"] <= 1.0 and 0.0 <= out["room"] <= 1.0


def test_radar_without_valid_present_is_ignored(tmp_path):
    cfg, e = make("live", tmp_path)
    e.set(presence=0.5)
    e.event(radar={"people": [[1, 1]]})
    e.event(radar={"present": True, "people": [[1, 1]]})
    out = e.step(0.1, 0.0)
    assert out["people"] == [] and out["presence"] == 0.5


# ---------------------------------------------------------------- voice

GOOD_VOICE = {"arousal": 0.7, "valence": 0.4, "conf": 0.5, "seconds": 3.2}


def test_acoustic_is_passed_on_for_the_debug_page_and_changes_nothing_else(tmp_path):
    ac = {"arousal": 0.8, "features": {"pitch": {"value": 40.1, "z": 1.2}}}
    _, plain = make("live", tmp_path)
    _, rich = make("live", tmp_path)
    plain.event(voice=GOOD_VOICE)
    rich.event(voice={**GOOD_VOICE, "acoustic": ac})
    a, b = plain.step(0.5, 1.0), rich.step(0.5, 1.0)
    assert b["voice"]["acoustic"] == ac and "acoustic" not in a["voice"]
    assert {k: v for k, v in b.items() if k != "voice"} == {k: v for k, v in a.items() if k != "voice"}
    rich.event(voice={**GOOD_VOICE, "acoustic": "junk"})
    assert "acoustic" not in rich.step(0.1, 2.0)["voice"]


def test_acoustic_only_voice_is_shown_but_moves_neither_energy_nor_tone(tmp_path):
    ac = {"arousal": 0.9, "trust": 0.5, "features": {"pitch": {"value": 40.1, "z": 1.2}}}
    _, none = make("live", tmp_path)
    _, only = make("live", tmp_path)
    only.event(voice={"seconds": 3.2, "acoustic": ac})
    a, b = none.step(0.5, 1.0), only.step(0.5, 1.0)
    assert b["voice"]["acoustic"] == ac and b["voice"]["seconds"] == 3.2
    assert not {"arousal", "valence", "conf"} & set(b["voice"])
    assert {k: v for k, v in b.items() if k != "voice"} == {k: v for k, v in a.items() if k != "voice"}
    for _ in range(20):
        a, b = none.step(0.5, 2.0), only.step(0.5, 2.0)
    assert (b["energy"], b["tone"]) == (a["energy"], a["tone"])
    only.event(voice={"seconds": 3.2, "acoustic": ac, "arousal": 0.9})      # half a model reading: ignored whole
    assert "arousal" not in only.step(0.1, 3.0)["voice"]


def test_voice_is_none_until_received_then_ages(tmp_path):
    _, e = make("live", tmp_path)
    assert e.step(0.1, 0.0)["voice"] is None
    e.event(voice=GOOD_VOICE)
    first = e.step(0.5, 1.0)["voice"]
    assert {k: first[k] for k in GOOD_VOICE} == GOOD_VOICE and first["age"] == pytest.approx(0.5)
    assert e.step(2.0, 3.0)["voice"]["age"] == pytest.approx(2.5)
    e.event(voice={**GOOD_VOICE, "arousal": 0.1})            # a new one restarts the age
    out = e.step(0.1, 4.0)["voice"]
    assert out["arousal"] == 0.1 and out["age"] == pytest.approx(0.1)


def test_invalid_voice_is_ignored_whole(tmp_path):
    _, e = make("live", tmp_path)
    junk = [None, 5, "x", [], {}, {**GOOD_VOICE, "arousal": float("nan")}, {**GOOD_VOICE, "seconds": -1},
            {**GOOD_VOICE, "conf": "high"}, {**GOOD_VOICE, "valence": True}, {**GOOD_VOICE, "seconds": 10 ** 400},
            {k: v for k, v in GOOD_VOICE.items() if k != "conf"}]
    for v in junk:
        e.event(voice=v)
    assert e.step(0.1, 0.0)["voice"] is None
    e.event(voice=GOOD_VOICE)
    e.event(voice={**GOOD_VOICE, "arousal": float("inf")})   # a bad one does not replace a good one
    assert e.step(0.1, 0.1)["voice"]["arousal"] == 0.7


# ---------------------------------------------------------------- tone

def blend(dt, tau):
    return 1 - math.exp(-dt / tau)


def test_no_voice_tone_settles_and_energy_is_the_old_formula(tmp_path):
    cfg, e = make("demo", tmp_path)
    s = cfg["state"]
    e.set(room=0.8, phase=1.0)
    follow = slow = s["room_start"]
    for i in range(100):                                      # energy exactly as before the voice terms
        out = e.step(0.1, i)
        follow += (0.8 - follow) * blend(0.1, s["follow_tau"])
        slow += (0.8 - slow) * blend(0.1, s["guide_tau"])
        goal = s["goal_morning"] + (s["goal_night"] - s["goal_morning"]) * out["phase"]
        assert out["energy"] == pytest.approx(min(max(follow - s["lead"] * (slow - goal), 0), 1), abs=1e-12)
    out = run(e, 10 * s["tone_guide_tau"])
    assert out["tone"] == pytest.approx(0.5 + s["tone_lead"] * (s["tone_night"] - 0.5), abs=0.005)


def test_voice_valence_pulls_tone_then_fades(tmp_path):
    cfg, base = make("demo", tmp_path)
    _, e = make("demo", tmp_path)
    s = cfg["state"]
    for x in (base, e):
        x.set(phase=0.5)
    e.event(voice={**GOOD_VOICE, "valence": 0.95, "conf": 1.0})
    t = run(e, 8)["tone"]
    assert t > run(base, 8)["tone"] + 0.1
    later = run(e, 12 * s["voice_hold_seconds"])["tone"]      # the reading has faded; the guide has brought it back
    assert later == pytest.approx(run(base, 12 * s["voice_hold_seconds"])["tone"], abs=0.02)
    e.event(voice={**GOOD_VOICE, "valence": 0.05, "conf": 1.0})
    assert run(e, 8)["tone"] < later - 0.1                    # a low-valence reading pulls it down


def test_zero_conf_voice_does_nothing(tmp_path):
    _, a = make("demo", tmp_path)
    _, b = make("demo", tmp_path)
    b.event(voice={"arousal": 1.0, "valence": 1.0, "conf": 0.0, "seconds": 3.0})
    for i in range(200):
        out_a, out_b = a.step(0.1, i), b.step(0.1, i)
        assert out_b["tone"] == out_a["tone"] and out_b["energy"] == out_a["energy"]


def test_set_tone_drives_then_guide_then_release(tmp_path):
    cfg, e = make("demo", tmp_path)
    s = cfg["state"]
    e.set(tone=0.0, phase=0.5)
    quick = run(e, 5 * s["tone_follow_tau"])["tone"]
    assert quick < 0.1
    slow = run(e, 3 * s["tone_guide_tau"])["tone"]
    assert quick < slow < 0.4                                 # the guide brings it part-way back
    e.set(tone=None)                                          # back to the (absent) voice: heard = 0.5
    assert run(e, 10 * s["tone_guide_tau"])["tone"] == pytest.approx(0.5, abs=0.01)


def test_voice_arousal_moves_energy_not_room(tmp_path):
    _, base = make("demo", tmp_path)
    _, hi = make("demo", tmp_path)
    _, lo = make("demo", tmp_path)
    for x in (base, hi, lo):
        x.set(room=0.5, phase=0.3)
    hi.event(voice={**GOOD_VOICE, "arousal": 1.0, "conf": 1.0})
    lo.event(voice={**GOOD_VOICE, "arousal": 0.0, "conf": 1.0})
    o_base, o_hi, o_lo = (run(x, 6) for x in (base, hi, lo))
    assert o_hi["energy"] > o_base["energy"] + 0.05 and o_lo["energy"] < o_base["energy"] - 0.05
    assert o_hi["room"] == o_lo["room"] == o_base["room"] == 0.5


def test_junk_tone_is_ignored_like_junk_phase(tmp_path):
    _, a = make("demo", tmp_path)
    _, b = make("demo", tmp_path)
    for junk in (float("nan"), "x", [], True, 10 ** 400):
        b.set(tone=junk)
    for i in range(50):
        assert b.step(0.1, i)["tone"] == a.step(0.1, i)["tone"]
    b.set(tone=0.0)
    b.set(tone="x")                                           # junk hands it back, like phase
    assert b.tone_override is None



def test_voice_heard_tone_follows_the_formula_exactly(tmp_path):
    cfg, e = make("demo", tmp_path)
    s = cfg["state"]
    e.set(phase=0.5)
    e.event(voice={"arousal": 0.5, "valence": 1.0, "conf": 0.5, "seconds": 3.0})
    dt = 5.0                                                  # one step: the reading is dt old, phase is 0.5 from the first step
    out = e.step(dt, 1_700_000_000.0)
    w = 0.5 * math.exp(-dt / s["voice_hold_seconds"])         # conf x decay
    heard = 0.5 + (1.0 - 0.5) * w
    follow = 0.5 + (heard - 0.5) * blend(dt, s["tone_follow_tau"])
    slow = 0.5 + (heard - 0.5) * blend(dt, s["tone_guide_tau"])
    goal = s["tone_morning"] + (s["tone_night"] - s["tone_morning"]) * 0.5
    assert out["tone"] == pytest.approx(follow - s["tone_lead"] * (slow - goal), abs=1e-9)


def test_voice_energy_push_fades_sooner_than_the_tone_pull(tmp_path):
    cfg, base = make("demo", tmp_path)
    _, e = make("demo", tmp_path)
    s = cfg["state"]
    assert s["voice_energy_hold_seconds"] * 3 < s["voice_hold_seconds"]
    for x in (base, e):
        x.set(room=0.5, phase=0.5)
    e.event(voice={**GOOD_VOICE, "arousal": 1.0, "valence": 1.0, "conf": 1.0})
    early = run(e, 3 * s["follow_tau"])
    ref = run(base, 3 * s["follow_tau"])
    push_early = early["energy"] - ref["energy"]
    assert push_early > 0.05                                  # the reading lifts energy at first
    gap = 5 * s["voice_energy_hold_seconds"] - 3 * s["follow_tau"]
    late, ref_late = run(e, gap), run(base, gap)
    assert abs(late["energy"] - ref_late["energy"]) < 0.25 * push_early     # the energy push is mostly gone
    assert late["tone"] - ref_late["tone"] > 0.1                            # the tone pull is still there


# ---------------------------------------------------------------- pin

def test_pin_shows_exactly_the_pinned_values(tmp_path):
    _, e = make("demo", tmp_path)
    e.set(pin={"energy": 0.95, "tone": 0.12})
    for out in (e.step(0.1, 0.0), run(e, 30)):
        assert out["energy"] == 0.95 and out["tone"] == 0.12
    e.set(pin={"energy": 0.2, "tone": 0.7})                   # a new pin replaces the old one
    assert (e.step(0.1, 99.0)["energy"], e.step(0.1, 99.1)["tone"]) == (0.2, 0.7)


def test_state_message_reports_the_active_pin(tmp_path):
    _, e = make("demo", tmp_path)
    assert e.step(0.1, 0.0)["pin"] is None
    e.set(pin={"energy": 0.95, "tone": 0.12})
    assert e.step(0.1, 0.1)["pin"] == {"energy": 0.95, "tone": 0.12}
    e.set(pin={"energy": 0.5})                                # junk releases it
    assert e.step(0.1, 0.2)["pin"] is None


def test_junk_pin_acts_as_no_pin(tmp_path):
    junk = [None, 5, "x", [], {}, {"energy": 0.5}, {"tone": 0.5}, {"energy": float("nan"), "tone": 0.5},
            {"energy": 0.5, "tone": "high"}, {"energy": True, "tone": 0.5}, {"energy": 0.5, "tone": None},
            {"energy": 10 ** 400, "tone": 0.5}]
    for j in junk:
        _, plain = make("demo", tmp_path)
        _, e = make("demo", tmp_path)
        e.set(pin=j)
        for i in range(30):
            assert e.step(0.1, i) == plain.step(0.1, i)
    _, e = make("demo", tmp_path)
    e.set(pin={"energy": 0.9, "tone": 0.9})
    e.set(pin={"energy": 0.9})                                # junk after a good pin releases it
    assert e.pin is None


def test_out_of_range_pin_numbers_are_clipped(tmp_path):
    _, e = make("demo", tmp_path)
    e.set(pin={"energy": 3, "tone": -2})
    out = e.step(0.1, 0.0)
    assert out["energy"] == 1.0 and out["tone"] == 0.0


def test_releasing_the_pin_returns_at_once_to_the_unpinned_filters(tmp_path):
    _, plain = make("demo", tmp_path)
    _, e = make("demo", tmp_path)
    for x in (plain, e):
        x.set(room=0.8, phase=0.6)
    e.set(pin={"energy": 0.1, "tone": 0.9})
    voice = {**GOOD_VOICE, "valence": 0.1, "arousal": 0.9, "conf": 1.0}
    for i in range(100):
        if i == 20:
            plain.event(voice=voice)
            e.event(voice=voice)
        a, b = plain.step(0.1, i), e.step(0.1, i)
        assert (b["energy"], b["tone"]) == (0.1, 0.9)
        assert a["energy"] != 0.1
    e.set(pin=None)
    a, b = plain.step(0.1, 100.0), e.step(0.1, 100.0)
    assert b["energy"] == a["energy"] and b["tone"] == a["tone"]


def test_pin_does_not_touch_other_outputs(tmp_path):
    _, plain = make("demo", tmp_path)
    _, e = make("demo", tmp_path)
    for x in (plain, e):
        x.set(room=0.7, phase=0.4, presence=0.3)
        x.event(play=1)
    e.set(pin={"energy": 0.0, "tone": 1.0})
    for i in range(50):
        a, b = plain.step(0.1, i), e.step(0.1, i)
        assert {k: v for k, v in b.items() if k not in ("energy", "tone", "pin")} == \
               {k: v for k, v in a.items() if k not in ("energy", "tone", "pin")}


def test_reactions_log_the_pinned_values(tmp_path):
    _, e = make("live", tmp_path)
    e.set(pin={"energy": 0.75, "tone": 0.05})
    e.step(0.1, 100.0)
    e.event(knob=1)
    e.set(pin=None)
    e.step(0.1, 101.0)
    e.event(knob=-1)
    first, second = rows(tmp_path)
    assert (first["energy"], first["tone"]) == (0.75, 0.05)
    assert (second["energy"], second["tone"]) == (e.energy, e.tone)
