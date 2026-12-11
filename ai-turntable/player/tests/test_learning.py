"""learning: experiments recover a room's reactions; leanings stay bounded; daily changes."""
import numpy as np

import cppn_engine as c
import learning as L


def _run(o, lr, truth, days, noise, rng, eps_per_day=40):
    """A clean synthetic room: each episode moves the numbers by gain * (what was shown) @ truth, plus noise."""
    for _ in range(days):
        for _ in range(eps_per_day):
            lr.start_episode()
            e = rng.uniform(-.6, .6, 3)
            shown = c.mixes(e, o).mean(0)
            for _ in range(3):
                lr.show(e)
            delta = 0.2 * shown @ truth + rng.normal(0, noise, 3)
            lr.episode(delta, 0.0, hour=12)
        lr.end_of_day()


def test_experiments_recover_the_rooms_offset():
    rng = np.random.default_rng(0)
    o = c.make_object(1); lr = L.Learner(o, seed=1)
    off = rng.normal(0, .3, c.TABLE.shape)
    _run(o, lr, np.clip(c.TABLE + off, -1, 1), days=40, noise=0.01, rng=rng)
    learned = o["table"] - c.TABLE
    agree = (learned * off).sum() / (np.linalg.norm(learned) * np.linalg.norm(off))
    assert agree > 0.6, agree
    assert 0.1 < o["gain"] < 0.35                      # true gain is 0.2


def test_without_evidence_the_table_stays_at_its_start():
    o = c.make_object(2); lr = L.Learner(o, seed=0)
    t0 = o["table"].copy()
    for _ in range(5):
        lr.end_of_day()
    assert np.allclose(o["table"], t0)


def test_leanings_stay_bounded_and_probes_are_cleared():
    rng = np.random.default_rng(3)
    o = c.make_object(3); lr = L.Learner(o, seed=3)
    for _ in range(300):
        lr.start_episode()
        for _ in range(3):
            lr.show(rng.uniform(-1, 1, 3))
        lr.episode(rng.normal(0, .5, 3), float(rng.uniform(-1, 1)), hour=int(rng.integers(24)))
        assert "probe" not in o
    assert np.abs(o["lean"]).max() <= L.RATES["lean_max"] + 1e-9


def test_daily_changes_respect_weight_ranges_and_cool_down():
    o = c.make_object(4); lr = L.Learner(o, seed=4)
    for _ in range(60):
        info = lr.end_of_day()
    assert np.abs(o["Win"]).max() <= 5 and np.abs(o["Wout"]).max() <= 5
    assert abs(o["temp"] - L.RATES["temp_floor"]) < 1e-9
    assert info["connections"] >= 1


def test_watcher_closes_an_episode_after_its_minutes_and_memory_round_trips(tmp_path):
    o = c.make_object(5); lr = L.Learner(o, seed=5); w = L.Watcher(lr, minutes=3)
    results = []
    for minute in range(9):
        w.begin([0.2, 0.1, 0.0], hour=10)
        results.append(w.end([0.2, 0.1 + 0.01 * minute, 0.0], goal=0.0))
    assert [r is not None for r in results] == [False, False, True] * 3
    lr.save(tmp_path / "object.pkl")
    back = L.Learner.load(tmp_path / "object.pkl")
    assert np.allclose(back.o["table"], o["table"]) and back._rhythm.keys() == lr._rhythm.keys()


def test_someone_leaving_closes_the_episode_early():
    lr = L.Learner(c.make_object(6), seed=6); w = L.Watcher(lr, minutes=15)
    for minute in range(4):
        w.begin([0, 0, 0], hour=9)
        out = w.end([0, 0, 0], goal=0.0, left=(minute == 3))
    assert out is not None and lr._today[-1] < 0      # judged then, and leaving counts against it
