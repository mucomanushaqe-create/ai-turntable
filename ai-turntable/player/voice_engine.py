"""voice engine: microphone samples -> one `voice` reading per utterance. Pure computation: no sound card, no network.

Segmenter cuts utterances, Baseline turns raw model values into "relative to this person", Reader joins them with
the model. Audio only ever lives in memory and is dropped after analysis.
"""

import collections
import json
import math
import os
import time
from pathlib import Path

import numpy as np

import common
from mic import Level


def _clip01(x: float) -> float:
    if x != x:                                  # nan
        return 0.0
    return min(max(x, 0.0), 1.0)


def short_error(exc) -> str:
    """One line for a status field: the exception's type and message, cut to 120 characters."""
    return f"{type(exc).__name__}: {exc}"[:120]


def _good(samples) -> bool:
    """A non-empty 1-D float32 array of finite numbers."""
    return (isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.ndim == 1
            and samples.size > 0 and bool(np.isfinite(samples).all()))


class Segmenter:
    """Loudness gate -> utterance-length segments. Memory is bounded by max_seconds + pre_seconds + start_seconds."""

    def __init__(self, cfg: dict):
        rate = cfg["sample_rate"]
        # the gate only reads db and floor_db; Level wants margin_db and span_db for its 0...1 value, which is unused here
        self.level = Level({"margin_db": 0.0, "span_db": 1.0, **cfg})
        self._chunk = max(1, int(cfg["block"]))
        self._rate = rate
        self._gate = cfg["gate_db"]
        self._start = cfg["start_seconds"]
        self._settle = cfg["settle_seconds"]    # gate stays closed this long (of audio) after the first block
        self._seeded = False
        self._hang = cfg["hang_seconds"]
        self._min = int(cfg["min_seconds"] * rate)
        self._max = max(1, int(cfg["max_seconds"] * rate))
        self._pre_frames = int((cfg["pre_seconds"] + cfg["start_seconds"]) * rate)
        self._pre = collections.deque()         # idle: recent (samples, excess_db, on) chunks
        self._pre_n = 0
        self._parts = None                      # active: the chunks of the segment so far; None = idle
        self._n = 0                             # frames in _parts
        self._excess = 0.0                      # sum of dB above the floor over the "on" chunks of the segment
        self._on_chunks = 0
        self._on_time = 0.0                     # idle: seconds the gate has been on without a break
        self._off_time = 0.0                    # active: seconds the gate has been off without a break
        self._tail = 0                          # active: frames at the end that are the quiet hang

    def feed(self, samples) -> list[tuple[np.ndarray, float]]:
        """A float32 mono block of any length. Returns the (samples, snr_db) of segments finished in it."""
        try:
            if not _good(samples):
                return []
            done = []
            for i in range(0, len(samples), self._chunk):
                self._step(samples[i:i + self._chunk], done)
            return done
        except Exception:
            return []

    def _step(self, x: np.ndarray, done: list) -> None:
        dt = len(x) / self._rate
        ms = float(np.mean(np.square(x, dtype=np.float64)))
        if not self._seeded and ms > 0:                 # start the floor and the level at the first real audio
            self._seeded = True
            first = max(self.level.min_db, min(0.0, 10.0 * math.log10(ms)))
            self.level.floor_db = self.level.db = first
        self.level.feed(ms, dt)
        excess = self.level.db - self.level.floor_db
        settling = self._settle > 0
        self._settle -= dt
        on = not settling and ms > 0 and excess >= self._gate   # digital silence says nothing to Level: count it as off
        if self._parts is None:
            self._pre.append((x.copy(), excess, on))
            self._pre_n += len(x)
            while len(self._pre) > 1 and self._pre_n - len(self._pre[0][0]) >= self._pre_frames:
                self._pre_n -= len(self._pre.popleft()[0])
            self._on_time = self._on_time + dt if on else 0.0
            if self._on_time >= self._start:
                self._parts, self._n, self._excess, self._on_chunks = [], 0, 0.0, 0
                self._off_time, self._tail = 0.0, 0
                backlog, self._pre, self._pre_n = list(self._pre), collections.deque(), 0
                for chunk in backlog:
                    self._add(*chunk, done)
            return
        self._add(x.copy(), excess, on, done)
        self._off_time = 0.0 if on else self._off_time + dt
        if self._off_time >= self._hang:
            self._finish(done, trim=True)

    def _add(self, x: np.ndarray, excess: float, on: bool, done: list) -> None:
        """Append a chunk to the active segment; at max_seconds cut it and go on in a new one."""
        while self._n + len(x) > self._max:
            room = self._max - self._n
            self._append(x[:room], excess, on)
            self._finish(done, trim=False)
            self._parts, self._n, self._excess, self._on_chunks, self._tail = [], 0, 0.0, 0, 0
            x = x[room:]
        self._append(x, excess, on)

    def _append(self, x: np.ndarray, excess: float, on: bool) -> None:
        if not len(x):
            return
        self._parts.append(x)
        self._n += len(x)
        if on:
            self._excess += excess
            self._on_chunks += 1
            self._tail = 0
        else:
            self._tail += len(x)

    def _finish(self, done: list, trim: bool) -> None:
        """Close the active segment (the quiet hang at its end is cut off when trim); keep it if long enough."""
        parts, n, tail = self._parts, self._n, self._tail
        excess, on_chunks = self._excess, self._on_chunks
        self._parts, self._n, self._excess, self._on_chunks, self._tail = None, 0, 0.0, 0, 0
        self._on_time = self._off_time = 0.0
        if not parts or not on_chunks:
            return
        samples = np.concatenate(parts)
        if trim and tail:
            samples = samples[:len(samples) - tail]
        if len(samples) >= max(self._min, 1):
            done.append((samples, excess / on_chunks))


class Baseline:
    """This person's long-term mean and spread of the model's raw arousal and valence, kept in a small JSON file."""

    DIMS = ("arousal", "valence")

    def __init__(self, cfg: dict, path: Path | None, clock=time.monotonic, dims=None, start_sd=None):
        """dims: the names to keep a mean and spread for (default: the model's arousal and valence);
        start_sd: {name: assumed spread while there is no data} (default: cfg["start_sd"] for every name)."""
        self.DIMS = tuple(dims) if dims is not None else Baseline.DIMS
        self._span_sd = cfg["span_sd"]
        self._start_sd = {d: (start_sd or {}).get(d, cfg["start_sd"]) for d in self.DIMS}
        self._sd_min = cfg["sd_min_segments"]          # weighted segments
        self._sd_floor = {d: cfg["sd_floor"] * self._start_sd[d] for d in self.DIMS}
        self._need = cfg["baseline_segments"]
        self._memory = cfg["baseline_memory"]
        self._every = cfg["save_seconds"]
        self.path = path
        self._clock = clock
        self._saved_at = -math.inf
        self._dirty = False
        self.discarded = False                  # a file was there but did not fit these names (or was corrupt): started fresh
        self.count = 0                          # segments folded in
        self.wsum = 0.0                         # their weights added up: what "how many segments" means for trust and memory
        self.mean = dict.fromkeys(self.DIMS, 0.0)
        self.var = dict.fromkeys(self.DIMS, 0.0)
        self._load()

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            data = json.loads(Path(self.path).read_text(encoding="utf-8"))
            count = data["count"]
            if set(data["mean"]) != set(self.DIMS) or set(data["var"]) != set(self.DIMS):
                raise ValueError("baseline file is for other names")
            mean = {d: float(data["mean"][d]) for d in self.DIMS}
            var = {d: float(data["var"][d]) for d in self.DIMS}
            wsum = float(data["wsum"])          # files from before the weighted baseline have none: start fresh
            ok = (isinstance(count, int) and not isinstance(count, bool) and count >= 0 and math.isfinite(wsum) and wsum >= 0
                  and all(math.isfinite(v) for v in (*mean.values(), *var.values())) and all(v >= 0 for v in var.values()))
            if not ok:
                raise ValueError("bad baseline file")
            self.count, self.wsum, self.mean, self.var = count, wsum, mean, var
        except FileNotFoundError:
            pass
        except Exception:                      # unreadable, corrupt or for other names: start fresh
            self.discarded = True

    def _sd(self, dim: str) -> float:
        if self.wsum < self._sd_min:
            return self._start_sd[dim]
        return max(math.sqrt(self.var[dim]), self._sd_floor[dim])

    def update(self, arousal: float, valence: float, weight: float) -> dict:
        """Raw values in; {"arousal", "valence", "trust"} out, judged against the baseline as it was before this one."""
        z, trust = self.observe({"arousal": arousal, "valence": valence}, weight)
        out = {d: _clip01(0.5 + z[d] / (2 * self._span_sd)) for d in self.DIMS}
        out["trust"] = trust
        return out

    def observe(self, raw: dict, weight: float) -> tuple[dict, float]:
        """Raw values by name in; ({name: z-score}, trust) out. z = (value - mean) / spread as the baseline was before
        this one; 0 while the baseline is empty. Then the values are folded in, weighted. Garbage changes nothing."""
        trust = min(self.wsum / self._need, 1.0) if self._need > 0 else 1.0
        if not all(isinstance(raw.get(d), (int, float)) and math.isfinite(raw[d]) for d in self.DIMS)                 or not (isinstance(weight, (int, float)) and math.isfinite(weight)):
            return dict.fromkeys(self.DIMS, 0.0), trust       # garbage says nothing: leave the baseline alone
        weight = _clip01(weight)
        z = {d: 0.0 if self.wsum <= 0 else (raw[d] - self.mean[d]) / self._sd(d) for d in self.DIMS}
        if weight > 0:                          # weighted running mean and variance
            self.wsum += weight
            alpha = weight / min(self.wsum, self._memory)
            for d in self.DIMS:
                delta = raw[d] - self.mean[d]
                self.mean[d] += alpha * delta
                self.var[d] = (1 - alpha) * (self.var[d] + alpha * delta * delta)
            self.count += 1
            self._dirty = True
            self._save_if_due()
        return z, trust

    def _save_if_due(self) -> None:
        if self._clock() - self._saved_at >= self._every:
            self.flush()

    def flush(self) -> None:
        """Write the file now (atomically) if anything changed. File errors are swallowed."""
        if self.path is None or not self._dirty:
            return
        try:
            self._saved_at = self._clock()
            path = Path(self.path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps({"mean": self.mean, "var": self.var, "count": self.count, "wsum": self.wsum}), encoding="utf-8")
            os.replace(tmp, path)
            self._dirty = False
        except Exception:
            pass


def _load_onnx(path: Path, threads: int, order=("arousal", "dominance", "valence")):
    """The ONNX file as a callable samples -> (arousal, valence, dominance). `order` is the order of the model's
    outputs ([voice] model_outputs): the audEERING model and Wav2Small both give arousal, dominance, valence.

    Verified on the real file: input `signal` (1, time) float32; outputs `hidden_states` (1, 1024) and `logits` (1, 3) =
    arousal, dominance, valence. The model normalises internally (same output for x, 5x and z-normalised x), so the raw
    16 kHz samples go in as they are.
    """
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 4              # onnxruntime stays off stderr
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    outputs = [o.name for o in session.get_outputs()]
    out = "logits" if "logits" in outputs else outputs[-1]

    def run(samples):
        y = np.asarray(session.run([out], {name: samples.reshape(1, -1)})[0]).reshape(-1)
        v = dict(zip(order, (float(x) for x in y)))
        return v["arousal"], v["valence"], v["dominance"]

    return run


class Acoustic:
    """The second, independent reading of arousal: openSMILE eGeMAPSv02 features of one segment, each compared with
    this person's own baseline, combined by the configured weights into one 0...1 number (0.5 = their usual).

    Nothing downstream reads it yet. Never raises out of read(). Only built when [voice.acoustic] enabled is true."""

    VOICED = "VoicedSegmentsPerSec*MeanVoicedSegmentLengthSec"     # their product is the share of voiced time

    def __init__(self, cfg: dict, rate: int, path: Path | None = None, clock=time.monotonic, extractor=None):
        """cfg: the [voice] table (its [voice.acoustic] table holds the acoustic parameters)."""
        a = cfg["acoustic"]
        self.error = ""                         # why it is not ready, or the last failed read; "" when all is well
        self._rate = rate
        self._min_voiced = a["min_voiced_share"]
        self._span_sd = cfg["span_sd"]
        self._features = [(f["name"], f["column"], float(f["weight"]), float(f["start_sd"])) for f in a["features"]]
        self._total = sum(abs(w) for _, _, w, _ in self._features)
        names = {f[0] for f in self._features}       # the dominance rule reuses the same features' z-scores
        self._dom = {n: float(w) for n, w in a.get("dominance", {}).items() if n in names}
        self._dom_total = sum(abs(w) for w in self._dom.values())
        self.baseline = Baseline({**cfg, **a}, path, clock, dims=[f[0] for f in self._features],
                                 start_sd={name: sd for name, _, _, sd in self._features})
        if self.baseline.discarded:
            print("voice: the saved acoustic baseline does not fit the configured features; starting a new one", flush=True)
        self._extract = extractor
        if extractor is None:
            try:
                import opensmile
                smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                        feature_level=opensmile.FeatureLevel.Functionals)
                self._extract = lambda x: smile.process_signal(x, self._rate).iloc[0].to_dict()
            except Exception as exc:            # no package, or it will not start
                self.error = short_error(exc)
        self.ready = self._extract is not None and self._total > 0

    @property
    def status(self) -> str:
        """For the alive message: "on" or the short error."""
        return self.error or "on"

    @staticmethod
    def _value(row: dict, expr: str) -> float:
        """A column's value, or the product of several written as `a*b`."""
        out = 1.0
        for col in expr.split("*"):
            out *= float(row[col.strip()])
        return out

    def read(self, samples, weight: float) -> dict | None:
        """One segment (float32 mono) -> {"arousal", "trust", "features": {name: {"value", "z"}}}; None if failed, or if
        there was too little voiced speech to say anything (then the baseline is left alone). weight as for Baseline.observe."""
        if not self.ready or not _good(samples):
            return None
        try:
            row = self._extract(samples)
            voiced = self._value(row, self.VOICED)
            if not math.isfinite(voiced):
                raise ValueError("voiced share is not finite")
            if voiced < self._min_voiced:
                self.error = ""
                return None
            raw = {n: self._value(row, col) for n, col, _, _ in self._features}
            if not all(math.isfinite(v) for v in raw.values()):
                raise ValueError("a feature is not finite")
            z, trust = self.baseline.observe(raw, weight)
            span = self._span_sd                # one feature far off cannot count for more than span_sd
            mean_z = sum(w * min(max(z[n], -span), span) for n, _, w, _ in self._features) / self._total
            self.error = ""
            out = {"arousal": round(_clip01(0.5 + mean_z / (2 * span)), 3), "trust": round(trust, 3),
                   "features": {n: {"value": round(raw[n], 3), "z": round(z[n], 2)} for n in raw}}
            if self._dom_total > 0:
                dom_z = sum(w * min(max(z[n], -span), span) for n, w in self._dom.items()) / self._dom_total
                out["dominance"] = round(_clip01(0.5 + dom_z / (2 * span)), 3)
            return out
        except Exception as exc:
            self.error = short_error(exc)
            return None

    def flush(self) -> None:
        self.baseline.flush()


class Reader:
    """One finished segment -> the `voice` object of MESSAGES.md. Never raises."""

    def __init__(self, cfg: dict, model=None, path: Path | None = None, clock=time.monotonic):
        self._rate = cfg["sample_rate"]
        self._full_s = cfg["full_seconds"]
        self._full_snr = cfg["full_snr_db"]
        self._cold = cfg["cold_conf"]
        self.baseline = Baseline(cfg, path, clock)
        dpath = None if path is None else Path(path).with_name(Path(path).stem + "_dominance.json")
        self.dom_baseline = Baseline(cfg, dpath, clock, dims=("dominance",))   # its own file: the old baseline file stays valid
        self.errors = 0             # reads that failed
        self.error = ""             # why there is no model, or the last failed read; "" when all is well
        self.model = model
        if model is None and cfg["model"]:      # "" = no model wanted: not an error
            file = common.ROOT / cfg["model"]
            try:
                if not file.is_file():
                    raise FileNotFoundError(f"no model file at {cfg['model']}")
                self.model = _load_onnx(file, cfg["model_threads"], tuple(cfg.get("model_outputs", ("arousal", "dominance", "valence"))))
            except Exception as exc:        # missing file, missing onnxruntime, bad file
                self.error = short_error(exc)
        self.has_model = self.model is not None
        self.acoustic = None
        self.acoustic_error = ""
        if cfg.get("acoustic", {}).get("enabled"):
            apath = None if path is None else Path(path).with_name(Path(cfg["acoustic"]["baseline_file"]).name)
            try:
                self.acoustic = Acoustic(cfg, self._rate, apath, clock)
            except Exception as exc:        # a broken [voice.acoustic] table must not stop the model
                self.acoustic_error = short_error(exc)
        self.ready = self.has_model or (self.acoustic is not None and self.acoustic.ready)

    @property
    def acoustic_status(self) -> str:
        """"on" / "off" / short error, for the alive message."""
        return self.acoustic.status if self.acoustic is not None else self.acoustic_error or "off"

    def read(self, samples, snr_db: float) -> dict | None:
        if not self.ready or not _good(samples):
            return None
        try:
            seconds = len(samples) / self._rate
            if not math.isfinite(snr_db):
                raise ValueError("snr is not finite")
            weight = _clip01(seconds / self._full_s) * _clip01(snr_db / self._full_snr)
            if not self.has_model:              # acoustic only: no arousal, valence or conf; None if it heard nothing
                heard = self.acoustic.read(samples, weight)
                self.error = ""
                if heard is not None:           # its own confidence, by the model's rule, so state can weigh it
                    heard["conf"] = round(_clip01(weight * (self._cold + (1 - self._cold) * heard["trust"])), 3)
                return None if heard is None else {"seconds": round(seconds, 3), "acoustic": heard}
            got = [float(v) for v in self.model(samples)]
            if len(got) not in (2, 3):
                raise ValueError("the model must give (arousal, valence) or (arousal, valence, dominance)")
            arousal, valence = got[0], got[1]
            dominance = got[2] if len(got) > 2 else None    # a model with two outputs gives no dominance
            if not (math.isfinite(arousal) and math.isfinite(valence)):
                raise ValueError("model output is not finite")
            rel = self.baseline.update(arousal, valence, weight)
            conf = weight * (self._cold + (1 - self._cold) * rel["trust"])
            self.error = ""
            out = {"arousal": round(rel["arousal"], 3), "valence": round(rel["valence"], 3),
                   "conf": round(_clip01(conf), 3), "seconds": round(seconds, 3)}
            if dominance is not None and math.isfinite(dominance):
                z, _ = self.dom_baseline.observe({"dominance": dominance}, weight)
                out["dominance"] = round(_clip01(0.5 + z["dominance"] / (2 * self.baseline._span_sd)), 3)
            if self.acoustic is not None:       # its own failures stay inside it; the model's reading goes out regardless
                heard = self.acoustic.read(samples, weight)
                if heard is not None:
                    out["acoustic"] = heard
            return out
        except Exception as exc:
            self.errors += 1
            self.error = short_error(exc)
            return None

    def flush(self) -> None:
        self.baseline.flush()
        self.dom_baseline.flush()
        if self.acoustic is not None:
            self.acoustic.flush()
