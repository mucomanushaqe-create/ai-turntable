"""Ninety days in two invented rooms, run on the real state program, engine and learner (player/).
Only the rooms are invented: who is there when, and how they truly react to each function (ROOMS, offsets).
The object never sees that: it only gets the sensors' noisy readings."""
import calendar, copy, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "player"))
import numpy as np
import common, cppn_engine as c, learning as L
from state import StateEngine

DAYS, EP = 90, 15                                  # days; minutes per episode
SNAP = [0, 1, 3, 7, 14, 30, 60, 90]                # days whose object is kept for the pictures
START = calendar.timegm((2026, 12, 7, 0, 0, 0))    # a Monday, midnight UTC


def offsets(kind):
    """How this room's people really differ from the object's own measured table (P, A, D per unit shown)."""
    off = np.zeros((8, 3)); i = {n: k for k, n in enumerate(c.NAMES)}
    if kind == "home":     # quiet household: smooth shapes soothe, busy ones irritate
        for n in ("gaussian", "tanh", "cos"): off[i[n]] += (.30, -.20, .10)
        for n in ("noise", "sawtooth", "stacked sines"): off[i[n]] += (-.35, .15, -.20)
    else:                  # lively studio: busy patterns energise and please, plain ones bore
        for n in ("stacked sines", "noise", "cos"): off[i[n]] += (.35, .20, .15)
        for n in ("tanh", "relu", "gaussian"): off[i[n]] += (-.30, -.10, -.10)
    return off


ROOMS = {
    "home": dict(seed=11, people=2, hours=[(7, 9), (18, 23)], weekend=[(9, 23)],
                 base=lambda h: (.10, .25 if h < 12 else (-.05 if h < 21 else -.45), 0.0)),
    "studio": dict(seed=12, people=4, hours=[(9, 19)], weekend=[(12, 17)],
                   base=lambda h: (.20, .40 if h < 17 else .15, .20)),
}


def run_room(name, days=DAYS, log=print):
    R = ROOMS[name]; rng = np.random.default_rng(R["seed"])
    truth = np.clip(c.TABLE + offsets(name), -1, 1)
    truth_in = np.clip(c.IN_TABLE + rng.normal(0, .15, c.IN_TABLE.shape), -1, 1)
    cfg = common.load_config("live"); cfg["state"]["reactions_file"] = os.path.join(tempfile.gettempdir(), f"reactions_{name}.jsonl")
    st = StateEngine(cfg); st.set(awake=1)
    obj = c.make_object(1); learner = L.Learner(obj, seed=R["seed"]); watch = L.Watcher(learner, EP)
    snaps, rows, strip = {0: copy.deepcopy(obj)}, [], {}
    e_true = np.zeros(3)
    for day in range(days):
        mood = rng.normal(0, .15, 3)                                       # each day starts a little different
        left_until = -1; watch.absent()
        hours = R["weekend"] if day % 7 >= 5 else R["hours"]
        for minute in range(1440):
            clock = START + (day * 1440 + minute) * 60; h = minute / 60
            present = any(a <= h < b for a, b in hours) and minute > left_until
            base = np.array(R["base"](h)) + mood
            if not present:
                watch.absent()
                st.event(radar={"present": 0, "people": [], "online": ["front"]}); st.step(60, clock)
                e_true += .05 * (base - e_true)
                continue
            out = st.step(60, clock)
            e_show = watch.begin([2 * out["tone"] - 1, 2 * out["energy"] - 1, 2 * out["dominance"] - 1], h)
            push = c.mixes(e_show, obj).mean(0) @ truth + c.input_mixes(e_show, obj).mean(0) @ truth_in
            e_true = np.clip(e_true + .05 * (base - e_true) + .02 * push + rng.normal(0, .03, 3), -1, 1)
            sensed = np.clip(e_true + rng.normal(0, .08, 3), -1, 1)       # the sensors' reading, with noise
            v = (sensed + 1) / 2
            st.event(voice={"arousal": float(v[1]), "valence": float(v[0]), "dominance": float(v[2]), "conf": .7, "seconds": 3.0},
                     body={"heart_bpm": float(68 + 18 * sensed[1]), "breath_bpm": float(14 + 4 * sensed[1])},
                     radar={"present": 1, "people": [[.3 * k, -1.5 - .3 * k] for k in range(R["people"])], "online": ["front"]})
            left = e_true[0] - abs(e_true[1] - base[1]) < -.55 and rng.random() < .05   # someone has had enough
            if left:
                left_until = minute + 90
            if day == days - 1 and minute % 60 == 0:
                strip[minute // 60] = e_show.copy()
            goal = 2 * (st.cfg["goal_morning"] + (st.cfg["goal_night"] - st.cfg["goal_morning"]) * st.phase) - 1
            watch.end(sensed, goal, left)
        info = learner.end_of_day()
        learned, true_off = obj["table"] - c.TABLE, truth - c.TABLE
        agree = float((learned * true_off).sum() / (np.linalg.norm(learned) * np.linalg.norm(true_off) + 1e-9))
        rows.append(dict(day=day + 1, score=info["score"], temp=info["temp"], connections=info["connections"],
                         dist=float(np.abs(obj["table"] - truth).mean()), cos=agree))
        if day + 1 in SNAP:
            snaps[day + 1] = copy.deepcopy(obj)
        log(f"{name} day {day + 1}: agree {agree:+.2f}  score {info['score']:+.2f}")
    return dict(log=rows, snaps=snaps, truth=truth, day0_dist=float(np.abs(c.TABLE - truth).mean()), strip=strip)


def run(days=DAYS, log=print):
    return {n: run_room(n, days, log) for n in ROOMS}
