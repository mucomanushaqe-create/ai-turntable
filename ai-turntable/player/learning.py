"""learning: how one object changes with its room over days. The same code runs in the simulation (site/days.py)
and on the device (record.py): Watcher turns minutes into episodes, Learner changes the object.

Four mechanisms, as designed in the report ("How the object learns its own meanings"):

1. Experiments and the nightly fit (the tables). Now and then, for one 15-minute episode, the object favours one
   function and one input pattern picked at random. What it credits is only the difference the experiment made:
   what it showed minus what it would have shown at that same moment without the experiment, and how the room's
   three numbers moved minus how they usually move at that hour. Ordinary episodes teach it only that usual
   movement, because outside experiments what it shows follows the room, so its effect cannot be told apart from
   where the room was already heading. An episode cut short by someone leaving is judged up to that moment; one
   cut short by the room emptying is dropped. Each night it fits its tables to all experiments so far by ridge
   regression (least squares pulled toward the self-measured starting table, worth a set number of experiments),
   fitting at the same time how strongly this room responds overall (the gain). Old evidence fades slowly.
   Leanings: each experiment that scored better than usual at that hour nudges the leanings toward what it showed
   more of, worse away. Leanings are capped and fade back a little each night, so the three numbers always matter.
2. Drift (once a day). Weights move by a small random step, kept inside the +-5 range.
3. Grow and prune (once a day). One node-to-node connection is tried; it is kept only if the next day scores at
   least as well as the day before, otherwise removed. The idea follows NEAT (Stanley and Miikkulainen 2002):
   structure is added a little at a time and kept only when it helps.
4. Settling (once a day). Mixes start soft so the object tries many combinations, then sharpen: the softmax
   temperature falls from 1.0 toward a floor (explore, then exploit). Experiments become rarer as it settles but
   never stop.

Every rate here is a start value (the "learning speeds" left open in the report). The object never sees a label or
a rating: only its own sensors.
"""

import pickle

import numpy as np

import cppn_engine as c

RATES = {
    "lean": 0.6,          # step for the leanings, per unit of reward above the usual
    "drift": 0.04,        # daily random step for weights, as a fraction of the +-5 range
    "temp_decay": 0.975,  # daily factor on the softmax temperature
    "temp_floor": 0.45,
    "grow_weight": 0.8,   # spread of a trial connection's weight
    "explore": 0.6,      # share of episodes that experiment at the start; shrinks with the temperature
    "explore_floor": 0.3,  # it never stops experimenting entirely
    "probe": 2.0,         # how strongly an experiment favours its function (added to that function's score)
    "rhythm": 0.3,        # how fast the usual change at each hour is learned
    "lean_max": 1.5,      # largest leaning, so the three numbers always still matter (scores span about +-3)
    "lean_fade": 0.02,    # share of a leaning's change that fades back each night
    "prior": 100.0,       # how many experiments' worth of trust the self-measured starting table keeps
    "forget": 0.995,      # share of the evidence kept each night (half-life about 140 days)
}
EFFECT = 0.3              # starting guess for the gain (how strongly the room responds); learned from day one


class Learner:
    def __init__(self, obj: dict, seed: int = 0, rates: dict | None = None):
        self.o = obj
        self.o.setdefault("temp", c.TEMP)
        self.o.setdefault("strength", c.STRENGTH)
        self.r = dict(RATES, **(rates or {}))
        self.rng = np.random.default_rng(seed)
        self._shown = np.zeros(len(c.NAMES)); self._shown_in = np.zeros(len(c.IN_NAMES))
        self._node = np.zeros((c.NH, len(c.NAMES))); self._inp = np.zeros((c.NI, len(c.IN_NAMES)))
        self._n = 0
        self._trial = None          # (i, j, previous weight) of the connection on trial
        self._yesterday = None      # last day's mean reward
        self._today = []
        self._rhythm = {}           # hour -> usual change of the three numbers over an episode at that hour
        self._prior = {k: obj[k].copy() for k in ("table", "in_table")}   # the self-measured tables it started with
        self._lean0 = {k: obj[k].copy() for k in ("lean", "in_lean")}     # leanings it was born with
        self._XX = {k: np.zeros((len(obj[k]),) * 2) for k in self._prior}  # evidence from experiments, summed
        self._XY = {k: np.zeros(obj[k].shape) for k in self._prior}
        self.o.setdefault("gain", EFFECT)
        self._count = 0.0            # how many experiments the evidence holds (fading with it)

    # ---- at the start of an episode: maybe experiment
    def start_episode(self) -> None:
        p = self.r["explore"] * (self.o["temp"] - self.r["temp_floor"]) / (c.TEMP - self.r["temp_floor"] + 1e-9)
        self.o.pop("probe", None); self.o.pop("in_probe", None)
        if self.rng.random() < max(p, self.r["explore_floor"]):
            pr = np.zeros(len(c.NAMES)); pr[self.rng.integers(len(c.NAMES))] = self.r["probe"]
            pi = np.zeros(len(c.IN_NAMES)); pi[self.rng.integers(len(c.IN_NAMES))] = self.r["probe"]
            self.o["probe"], self.o["in_probe"] = pr, pi

    def shown(self, e):
        """The numbers the object shows: always the room's (experiments change the mix, not the numbers)."""
        return np.asarray(e, float)

    # ---- during an episode: remember what was shown
    def show(self, e) -> None:
        """Remember what was shown, as the change an experiment made compared with what the object would have
        shown at this same moment without it (so the room's own drift and the object's following cancel out)."""
        M = c.mixes(e, self.o); IM = c.input_mixes(e, self.o)
        if "probe" in self.o:
            p, ip = self.o.pop("probe"), self.o.pop("in_probe")
            M0 = c.mixes(e, self.o); IM0 = c.input_mixes(e, self.o)
            self.o["probe"], self.o["in_probe"] = p, ip
            M, IM = M - M0, IM - IM0
        else:
            M, IM = np.zeros_like(M), np.zeros_like(IM)
        self._node += M; self._inp += IM; self._shown += M.mean(0); self._shown_in += IM.mean(0); self._n += 1

    def drop_episode(self) -> None:
        """Forget an unfinished episode (the room emptied before it could be judged)."""
        self._shown[:] = 0; self._shown_in[:] = 0; self._node[:] = 0; self._inp[:] = 0; self._n = 0
        self.o.pop("probe", None); self.o.pop("in_probe", None)

    # ---- end of an episode
    def episode(self, delta, reward: float, hour: int = 0) -> dict:
        """delta: how the room's three numbers moved over the episode (as sensed). reward: -1...1.
        hour: hour of day the episode started, for the room's usual rhythm."""
        if self._n == 0:
            return {}
        s = self._shown / self._n; si = self._shown_in / self._n; node = self._node / self._n; inp = self._inp / self._n
        delta = np.asarray(delta, float)
        probing = "probe" in self.o
        self._shown[:] = 0; self._shown_in[:] = 0; self._node[:] = 0; self._inp[:] = 0; self._n = 0
        self.o.pop("probe", None); self.o.pop("in_probe", None)
        self._today.append(reward)
        usual = self._rhythm.get(hour)                                  # usual change and reward at this hour,
        if not probing:                                                 # learned from ordinary episodes only
            if usual is None:
                self._rhythm[hour] = [delta.copy(), reward]
            else:
                usual[0] += self.r["rhythm"] * (delta - usual[0]); usual[1] += self.r["rhythm"] * (reward - usual[1])
            return {"probe": False}
        if usual is None:
            return {"probe": True}
        effect = delta - usual[0]                                       # what the experiment changed, beyond the usual
        advantage = reward - usual[1]
        out = {"probe": True}
        for key, x in (("table", s), ("in_table", si)):               # x: what the experiment showed more or less
            self._XX[key] += np.outer(x, x); self._XY[key] += np.outer(x, effect)
        self._count += 1
        self.o["lean"] += self.r["lean"] * advantage * node
        self.o["in_lean"] += self.r["lean"] * advantage * inp
        L = self.r["lean_max"]
        np.clip(self.o["lean"], -L, L, out=self.o["lean"]); np.clip(self.o["in_lean"], -L, L, out=self.o["in_lean"])
        return out

    def _refit(self) -> None:
        """Each night: fit the tables to every experiment so far (ridge regression, i.e. least squares pulled
        toward the self-measured starting table when evidence is thin). How strongly the room responds overall
        (the gain) is fitted at the same time. Old evidence fades slowly, so a changed room is followed."""
        XX, XY = self._XX["table"], self._XY["table"]
        unit = {k: np.trace(self._XX[k]) / len(self._XX[k]) / max(self._count, 1e-9) for k in self._XX}
        T = self.o["table"]; g = self.o["gain"]
        for _ in range(5):                                             # alternate: strength given the table,
            den = float(np.trace(T.T @ XX @ T))                         # then the table given the strength
            if den > 1e-6:
                g = float(np.clip(np.trace(T.T @ XY) / den, 0.02, 1.0))
            lam = self.r["prior"] * g * g * unit["table"] + 1e-9
            T = np.clip(np.linalg.solve(g * g * XX + lam * np.eye(len(XX)), g * XY + lam * self._prior["table"]), -1, 1)
        self.o["table"], self.o["gain"] = T, g
        XXi, XYi = self._XX["in_table"], self._XY["in_table"]
        lam = self.r["prior"] * g * g * unit["in_table"] + 1e-9
        self.o["in_table"] = np.clip(np.linalg.solve(g * g * XXi + lam * np.eye(len(XXi)), g * XYi + lam * self._prior["in_table"]), -1, 1)
        self._count *= self.r["forget"]
        for d in (self._XX, self._XY):
            for v in d.values():
                v *= self.r["forget"]

    # ---- once a day
    def end_of_day(self) -> dict:
        r = self.r; o = self.o
        score = float(np.mean(self._today)) if self._today else 0.0
        kept = None
        if self._trial is not None:                                    # judge yesterday's trial connection
            i, j, old = self._trial
            kept = self._yesterday is None or score >= self._yesterday
            if not kept:
                o["Whh"][i, j] = old
            self._trial = None
        for key in ("Win", "Wout"):                                    # drift
            o[key] += self.rng.normal(0, r["drift"] * 5, o[key].shape)
            np.clip(o[key], -5, 5, out=o[key])
        # grow: try one connection from an earlier node to a later one that has none
        free = [(i, j) for i in range(c.NH) for j in range(i) if o["Whh"][i, j] == 0]
        if free:
            i, j = free[self.rng.integers(len(free))]
            self._trial = (i, j, 0.0)
            o["Whh"][i, j] = self.rng.normal(0, r["grow_weight"])
        o["temp"] = max(r["temp_floor"], o["temp"] * r["temp_decay"])  # settle
        for k, v0 in self._lean0.items():                              # leanings fade back unless they keep earning
            o[k] += r["lean_fade"] * (v0 - o[k])
        self._refit()
        self._yesterday, self._today = score, []
        return {"score": score, "kept": kept, "temp": o["temp"],
                "connections": int(np.count_nonzero(np.tril(o["Whh"], -1)))}

    # ---- memory: everything the object has learned, kept on disk between runs
    def save(self, path) -> None:
        keep = {k: v for k, v in self.__dict__.items() if k != "o"}
        with open(path, "wb") as f:
            pickle.dump({"object": self.o, "learner": keep}, f)

    @classmethod
    def load(cls, path) -> "Learner":
        with open(path, "rb") as f:
            d = pickle.load(f)
        self = cls.__new__(cls)
        self.__dict__.update(d["learner"]); self.o = d["object"]
        return self


class Watcher:
    """Turns minutes into 15-minute episodes, the same way in the simulation and on the device.
    Each minute someone is there: begin() with the numbers to show, then end() with the room's reading."""

    def __init__(self, learner: Learner, minutes: int = 15):
        self.L, self.minutes = learner, minutes
        self.vals, self.hour = [], 0

    def begin(self, e, hour: float):
        """Start an episode if none is running (it may be an experiment); return the numbers to show."""
        if not self.vals:
            self.L.start_episode(); self.hour = int(hour)
        e = self.L.shown(e)
        self.L.show(e)
        return e

    def end(self, reading, goal: float, left: bool = False) -> dict | None:
        """reading: the room's three numbers after this minute. goal: the time-of-day arousal target (-1..1).
        left: someone has just left, which closes the episode there and counts against it."""
        self.vals.append(np.asarray(reading, float))
        if len(self.vals) < self.minutes and not (left and len(self.vals) >= 4):
            return None
        v = np.array(self.vals); k = min(5, len(v) // 2); self.vals = []
        delta = v[-k:].mean(0) - v[:k].mean(0)
        toward = abs(v[:k, 1].mean() - goal) - abs(v[-k:, 1].mean() - goal)
        reward = float(np.clip((-1.0 if left else .5) + 2 * toward + .5 * v[:, 0].mean(), -1, 1))
        return self.L.episode(delta * self.minutes / len(v), reward, self.hour)

    def absent(self) -> None:
        """Nobody here: an unfinished episode is dropped."""
        self.vals = []
        self.L.drop_episode()
