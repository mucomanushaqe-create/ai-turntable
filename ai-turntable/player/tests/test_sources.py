"""The added sources for the three numbers: body, acoustic arousal on the Pi, movement, dominance."""
import common
from state import StateEngine


def engine(tmp_path):
    cfg = common.load_config("demo")
    cfg["state"]["reactions_file"] = str(tmp_path / "r.jsonl")
    e = StateEngine(cfg)
    e.set(phase=0.5, room=0.5)
    return cfg, e


def run(e, seconds, each=None, dt=0.1):
    out = None
    for i in range(round(seconds / dt)):
        if each:
            each(e, i * dt)
        out = e.step(dt, 1_700_000_000.0 + i * dt)
    return out


def test_no_new_sensors_changes_nothing(tmp_path):
    _, a = engine(tmp_path)
    out = run(a, 20)
    assert abs(out["dominance"] - 0.5) < 1e-9 and out["body"] is None and out["motion"] is None


def test_heart_rate_above_usual_raises_energy(tmp_path):
    _, calm = engine(tmp_path)
    run(calm, 60, lambda e, t: e.event(body={"heart_bpm": 65.0, "breath_bpm": 14.0}))
    base = run(calm, 1, lambda e, t: e.event(body={"heart_bpm": 65.0, "breath_bpm": 14.0}))["energy"]
    up = run(calm, 5, lambda e, t: e.event(body={"heart_bpm": 95.0, "breath_bpm": 22.0}))["energy"]
    assert up > base + 0.05


def test_acoustic_arousal_moves_energy_without_a_model(tmp_path):
    _, e = engine(tmp_path)
    base = run(e, 10)["energy"]
    e.event(voice={"seconds": 4.0, "acoustic": {"arousal": 0.95, "dominance": 0.5, "trust": 1.0, "conf": 0.8, "features": {}}})
    assert run(e, 3)["energy"] > base + 0.05


def test_dominance_follows_voice_model_and_acoustic(tmp_path):
    _, e = engine(tmp_path)
    e.event(voice={"arousal": 0.5, "valence": 0.5, "conf": 0.9, "seconds": 5.0, "dominance": 0.9,
                   "acoustic": {"arousal": 0.5, "dominance": 0.8, "trust": 1.0, "conf": 0.9, "features": {}}})
    assert run(e, 10)["dominance"] > 0.7
    e.event(voice={"arousal": 0.5, "valence": 0.5, "conf": 0.9, "seconds": 5.0, "dominance": 0.1})
    assert run(e, 10)["dominance"] < 0.35


def test_walking_toward_the_object_reads_as_approach(tmp_path):
    _, e = engine(tmp_path)
    pos = [3.0]
    def walk(e, t):
        pos[0] = max(pos[0] - 0.04, 0.5)           # 0.4 m/s toward the object while far
        e.event(radar={"present": 1, "people": [[0.0, -pos[0]]], "online": ["front"]})
    out = run(e, 4, walk)
    assert out["motion"]["approach"] > 0.8 and out["dominance"] > 0.55


def test_body_garbage_is_ignored(tmp_path):
    _, e = engine(tmp_path)
    for bad in (None, "x", {"heart_bpm": 500}, {"heart_bpm": float("nan")}, {"breath_bpm": True}):
        e.event(body=bad)
    assert run(e, 1)["body"] is None
