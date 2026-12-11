"""The [pi] tables of config.toml: folded in on the Raspberry Pi (Linux) only."""

import sys
import tomllib

import common


def raw() -> dict:
    with open(common.ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)


def test_laptop_ignores_pi_tables(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    cfg = common.load_config("demo")
    assert "pi" not in cfg
    assert cfg["screen"]["fullscreen"] == raw()["screen"]["fullscreen"]
    assert cfg["screen"]["render_scale"] == 1.0
    assert cfg["run"]["restart_clean"] is False


def test_pi_tables_fold_in_last(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    cfg = common.load_config("demo")
    assert "pi" not in cfg
    for table, values in raw()["pi"].items():
        for key, value in values.items():
            assert cfg[table][key] == value
    assert cfg["run"]["restart"] is True                       # untouched keys of the same table survive
    assert cfg["state"]["follow_tau"] == raw()["demo"]["state"]["follow_tau"]   # and so does the mode


MIC_KEYS = ("enabled", "device", "sample_rate", "channels", "channel", "block", "send_hz", "retry_seconds",
            "silent_seconds", "min_db", "floor_start_db", "attack_tau", "release_tau", "floor_fall_tau",
            "floor_rise_tau", "margin_db", "span_db")


def test_mic_table_is_complete_and_off_on_the_laptop(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    cfg = common.load_config("demo")
    assert all(k in cfg["mic"] for k in MIC_KEYS)
    assert cfg["mic"]["enabled"] is False


def test_pi_mic_values_win_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    cfg = common.load_config("demo")
    assert cfg["mic"]["enabled"] is True and cfg["mic"]["device"] == "mic_shared"
    assert cfg["mic"]["channels"] == 6
    assert cfg["mic"]["sample_rate"] == 16000 and "span_db" in cfg["mic"]     # untouched keys survive


def test_mic_code_reads_exactly_the_keys_in_config(monkeypatch):
    import mic
    import sense

    class Spy(dict):
        read = set()

        def __getitem__(self, key):
            Spy.read.add(key)
            return super().__getitem__(key)

    monkeypatch.setattr(sys, "platform", "win32")
    table = raw()["mic"]
    cfg = {"mic": Spy({**table, "enabled": True}), "state": {"room_start": 0.2}}
    assert sense.make_room(cfg, mic.Mic) is not None
    assert Spy.read == set(table)               # no unused key in the config, no key read that is missing


def test_pi_runs_voice_acoustic_only_on_the_shared_mic(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    pi = common.load_config("demo")
    assert "voice" in pi["run"]["programs"] and pi["voice"]["model"] == ""
    assert pi["mic"]["device"] == pi["voice"]["device"] == "mic_shared"
    for key, value in (("channels", 6), ("channel", 0), ("sample_rate", 16000)):      # what the dsnoop in pi/asoundrc gives
        assert pi["mic"][key] == pi["voice"][key] == value
    monkeypatch.setattr(sys, "platform", "win32")
    laptop = common.load_config("demo")
    assert "voice" not in laptop["run"]["programs"] and laptop["voice"]["model"] != ""

