"""Music engine: a seamless bed of warm synthesizer long tones that follows the room.

Pure computation (MESSAGES.md §5). Time advances only by n / sample_rate. Every
smoother, fade, crossfade and event is a function of the absolute sample index, so
the output does not depend on how the timeline is cut into blocks.

Signal path, per block:
    four layers of long tones, justly tuned on one pentatonic lattice: each note is a
    wavetable oscillator (a dark and a bright table, blended by brightness) plus a sine
    a fraction of a hertz above its fundamental, so only the fundamental slowly beats;
    on a chord change a layer whose note moves crossfades to the new one
  + sparkle notes (optional): sparse, quiet struck tones above the bed's highest note
  -> feedback-delay-network reverb with slowly modulated delays
  -> mix gain x master volume x needle gain -> soft limiter
"""

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.signal import freqz, lfilter

TABLE = 2048                     # samples per wavetable cycle
# ITU-R BS.1770 K-weighting (pre-filter and RLB high-pass), the standard loudness weighting.
# Used only to balance notes so that every chord is equally loud; defined at 48 kHz.
K_FILTERS = (([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585]),
             ([1, -2, 1], [1, -1.99004745483398, 0.99007225036621]))
SILENT = 1e-4                    # a layer gain below this is treated as silent
SPARK_END = 1e-3                 # a sparkle this far down its decay is dropped


def _num(state: dict, key: str, default: float) -> float:
    """state[key] as a finite number in [0, 1], or default."""
    try:
        v = float(state.get(key, default))
    except (TypeError, ValueError, OverflowError):    # OverflowError: an int too big for a float
        return default
    return min(max(v, 0.0), 1.0) if np.isfinite(v) else default


def _ratio(r) -> float:
    return float(Fraction(str(r)))


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _rolloff(f, hz):
    """A steep low-pass on partial amplitudes: keeps the 2-4 kHz band, where a small driver
    turns shrill, nearly empty."""
    return 1.0 / (1.0 + (np.asarray(f) / hz) ** 4)


@lru_cache(maxsize=64)
def _decay(tau: float, n: int, sr: int) -> np.ndarray:
    return np.exp(-np.arange(1, n + 1) / max(tau * sr, 1e-9))


def _toward(y0: float, target: float, tau: float, n: int, sr: int) -> np.ndarray:
    """A one-pole smoother toward a constant target, sample by sample, in closed form."""
    return target + (y0 - target) * _decay(tau, n, sr)


def _k_power(recipe: list, f0: float, rolloff_hz: float) -> float:
    """K-weighted power of a harmonic tone: what a loudness meter makes of it."""
    f = f0 * np.arange(1, len(recipe) + 1)
    k = np.ones(len(f))
    for b, a in K_FILTERS:
        k *= np.abs(freqz(b, a, worN=f, fs=48000)[1])
    return float(np.sum((np.array(recipe) * _rolloff(f, rolloff_hz) * k) ** 2))


def _cycle(recipe: list, f0: float, rolloff_hz: float) -> np.ndarray:
    """One cycle of a harmonic tone: partial k has amplitude recipe[k-1], rolled off."""
    x = np.arange(TABLE) / TABLE
    wave = np.zeros(TABLE)
    for k, a in enumerate(recipe, start=1):
        wave += a * _rolloff(k * f0, rolloff_hz) * np.sin(2 * np.pi * (k * x + 0.37 * k * k))
    return wave


class _Bank:
    """Every note any layer can play, plus a plain sine, as four flat tables per row: dark,
    its slope, bright minus dark, its slope. Many oscillators are then read in one gather."""

    def __init__(self, notes: dict, st: dict):
        sine = np.sin(2 * np.pi * np.arange(TABLE) / TABLE)
        rows = [(sine, np.zeros(TABLE))]
        self.index, self.gain = {}, {}
        power = {key: _k_power(st["recipe_bright"][key[0]], key[1], st["rolloff_hz"]) for key in notes}
        for (layer, f) in sorted(notes):
            dark = _cycle(st["recipe_dark"][layer], f, st["rolloff_hz"])
            rows.append((dark, _cycle(st["recipe_bright"][layer], f, st["rolloff_hz"]) - dark))
            self.index[(layer, f)] = len(rows) - 1
            ref = np.mean([v for (i, _), v in power.items() if i == layer])
            self.gain[(layer, f)] = np.sqrt(ref / power[(layer, f)])   # every note of a layer equally loud
        self.flat = np.array([[w for t in r for w in (t, np.roll(t, -1) - t)] for r in rows],
                             dtype=np.float32).reshape(-1)

    def read(self, rows: np.ndarray, cyc: np.ndarray) -> tuple:
        """Dark tone and bright-minus-dark of K oscillators. rows: (K,); cyc: (K, n) in cycles."""
        pos = cyc * TABLE
        i = pos.astype(np.intp)
        fr = (pos - i).astype(np.float32)
        i += (rows * 4 * TABLE)[:, None]
        f = self.flat
        return f[i] + fr * f[i + TABLE], f[i + 2 * TABLE] + fr * f[i + 3 * TABLE]


class _Note:
    """One note of one layer, starting at sample `start`: the wavetable at f + drift_hz, and a
    sine beat_hz above that, which beats slowly against the fundamental only. The small drift
    keeps partials that two layers share from locking into a fixed phase (a fixed phase would
    make the chord's loudness a matter of chance); they drift past each other in seconds."""

    def __init__(self, f, row, gain, drift_hz, beat_hz, sr, start, phase0):
        self.f, self.row, self.gain, self.start = f, row, gain, start
        self.inc = np.array([f + drift_hz, f + drift_hz + beat_hz]) / sr
        self.ph = (phase0 - self.inc * start) % 1.0          # phase at sample 0


class _Reverb:
    """A feedback delay network (lines: a power of two) with damping in the loop and slowly
    modulated delay lengths, so steady partials do not sit on fixed room modes.

    Runs in chunks shorter than the shortest delay, so each chunk reads only samples already
    written. Modulation is a function of the absolute sample index: exact, vectorised, and
    independent of block size."""

    def __init__(self, r: dict, sr: int):
        self.sr = sr
        self.d = np.array(r["delays_ms"])[:, None] * sr / 1000
        lines = len(self.d)
        self.depth = r["mod_ms"] * sr / 1000
        self.rate = 2 * np.pi * np.array(r["mod_hz"])[:, None] / sr
        self.phase = 2 * np.pi * np.arange(lines)[:, None] / lines
        self.step = int(self.d.min() - 2)
        self.keep = int(self.d.max() + self.depth + 4)
        self.cap = self.keep + 8 * self.step
        self.gain = 10 ** (-3 * self.d / (r["rt60"] * sr))
        h = np.array([[1.0]])
        while h.shape[0] < lines:
            h = np.block([[h, h], [h, -h]])
        self.mixer = h / np.sqrt(lines)
        self.sign = np.where(np.arange(lines) % 2, -1.0, 1.0)
        self.rows = np.arange(lines)[:, None] * self.cap
        c = np.exp(-2 * np.pi * r["damping_hz"] / sr)
        self.b, self.a = [1 - c], [1, -c]
        self.reset()

    def reset(self):
        self.buf = np.zeros((len(self.d), self.cap))
        self.zi = np.zeros((len(self.d), 1))
        self.base = None                                   # absolute sample index of column 0

    def process(self, x: np.ndarray, g0: int) -> np.ndarray:
        if self.base is None:
            self.base = g0 - self.keep
        out = np.empty_like(x)
        flat = self.buf.reshape(-1)
        for s in range(0, len(x), self.step):
            seg = x[s:s + self.step]
            L, g = len(seg), g0 + s
            if g - self.base + L > self.cap:               # slide the history back to the start
                shift = g - self.base - self.keep
                self.buf[:, :self.keep] = self.buf[:, shift:shift + self.keep]
                self.base += shift
            t = g + np.arange(L)
            pos = t - self.d - self.depth * (0.5 + 0.5 * np.sin(self.rate * t + self.phase)) - self.base
            i = pos.astype(np.intp)
            fr = pos - i
            i += self.rows
            taps = flat[i] + fr * (flat[i + 1] - flat[i])
            taps, self.zi = lfilter(self.b, self.a, taps, axis=1, zi=self.zi)
            out[s:s + L] = self.sign @ taps / np.sqrt(len(self.d))
            col = g - self.base
            self.buf[:, col:col + L] = self.mixer @ (self.gain * taps) + self.sign[:, None] * seg
        return out


class _Needle:
    """How far the needle is down, 0..1, as a straight line re-aimed at every new awake_level.

    awake_level arrives as a staircase. On every step the line is re-aimed from where it is
    (so it never jumps): going down, it aims to reach 0 one state period before awake_level
    does, at the rate the staircase is moving; going up, it climbs at that rate. It never
    moves faster than a full swing in `min_seconds`, so even a jump of awake_level is a fade."""

    def __init__(self, period: float, min_seconds: float, sr: int):
        self.period, self.max_rate, self.sr = period * sr, 1.0 / (min_seconds * sr), sr
        self.n, self.slope, self.prev, self.since = 0.0, 0.0, 0.0, 0

    def run(self, v: float, k: np.ndarray) -> np.ndarray:
        if v != self.prev:
            dt = max(min(self.since, self.period), 1)        # samples one step of the staircase took
            rate = abs(v - self.prev) / dt
            if v > self.prev:
                self.slope = min(rate, self.max_rate)
            else:
                left = v / rate - dt if v > 0 else 0.0       # samples until just before it reaches 0
                self.slope = -min(self.n / max(left, 1.0), self.max_rate)
            self.prev, self.since = v, 0
        self.since += len(k)
        n = np.clip(self.n + self.slope * (k + 1), 0.0, 1.0)
        self.n = float(n[-1])
        return n


class MusicEngine:
    def __init__(self, cfg: dict, seed: int = 0):
        self.sr = sr = int(cfg["audio"]["sample_rate"])
        self.m = m = cfg["music"]
        s = cfg["state"]
        self.st = st = cfg["styles"][s["style"]]["music"]
        self.default = dict(m["missing"], volume=s["volume_start"], sparkle=s["sparkle_start"])
        tonic = st["tonic_hz"]
        self.chords = [[tonic * _ratio(r) for r in chord] for chord in st["chords"]]
        self.n_layers = len(self.chords[0])
        self.bank = _Bank({(i, f) for c in self.chords for i, f in enumerate(c)}, st)
        self.reverb = _Reverb(st["reverb"], sr)
        self.needle = _Needle(1.0 / s["rate_hz"], m["needle_min_seconds"], sr)
        rng_chord, self.rng_spark, rng_wander = (np.random.default_rng(q) for q in np.random.SeedSequence(seed).spawn(3))
        self.rng_chord = rng_chord
        self.wander_phase = rng_wander.uniform(0, 2 * np.pi, (self.n_layers, 2))
        self.sparkle_notes = sorted(tonic * _ratio(r) for r in st["sparkle_notes"])
        self.g = 0                                   # samples rendered so far: the only clock
        self.volume = None
        self.chord = None
        self.notes = [[] for _ in range(self.n_layers)]   # per layer: [old, new] while crossfading
        self._change_chord(0, 0.0, self.default["tone"])
        self.spark_seq, self.spark_amp, self.spark_pos, self.last_spark = 0, 0.0, 0.0, None
        self.levels = [0.0] * self.n_layers
        self._sleep()

    def _sleep(self):
        """Needle up and silent: forget everything that should float up again from nothing."""
        self.energy = self.phase = self.tone = None
        self.fade = np.zeros(self.n_layers)
        self.reverb.reset()
        self.voices = []
        self.next_spark = None

    # ---- harmony ---------------------------------------------------------

    def _change_chord(self, at: int, phase: float, tone: float):
        """Move to another chord in which every layer either holds or moves by at least
        `min_move_semitones`, so no layer ever crossfades between two close pitches. Among those,
        chords whose chord_tone is near the current tone are likelier."""
        m, st = self.m, self.st
        held = [layer[-1].f if layer else None for layer in self.notes]

        def smooth(c):
            return all(h is None or abs(12 * np.log2(f / h)) < 1e-6 or abs(12 * np.log2(f / h)) >= m["min_move_semitones"]
                       for f, h in zip(self.chords[c], held))
        others = [c for c in range(len(self.chords)) if c != self.chord]
        cands = [c for c in others if smooth(c)] or others or [0]
        near = np.exp(-((np.array([st["chord_tone"][c] for c in cands]) - tone) / m["chord_tone_width"]) ** 2)
        if not near.sum() > 0:                        # every candidate far away: all equal
            near = np.ones(len(cands))
        self.chord = int(self.rng_chord.choice(cands, p=near / near.sum()))
        for i, f in enumerate(self.chords[self.chord]):
            layer = self.notes[i]
            if layer and layer[-1].f == f:
                continue                              # a common tone simply holds
            start = at if layer else -10 ** 12        # the very first chord is already there
            note = _Note(f, self.bank.index[(i, f)], self.bank.gain[(i, f)], st["drift_hz"][i], st["beat_hz"][i], self.sr, start, 0.25 + 0.17 * i)
            self.notes[i] = layer[-1:] + [note]
        gap = m["chord_seconds"] * (1 + m["chord_late"] * phase)
        gap *= self.rng_chord.uniform(1 - m["chord_jitter"], 1 + m["chord_jitter"])
        self.next_chord = at + int(max(gap, m["xfade_seconds"] + 1.0) * self.sr)

    # ---- sparkle ---------------------------------------------------------

    def _spark_gap(self, e: float, p: float) -> int:
        m = self.m
        mean = m["sparkle_seconds"] * (1 + m["sparkle_quiet"] * (1 - e)) * (1 + m["sparkle_late"] * p)
        return int(mean * self.rng_spark.uniform(1 - m["sparkle_jitter"], 1 + m["sparkle_jitter"]) * self.sr)

    def _spark(self, at: int):
        """A sparkle note, never the one just played. Its amplitude follows how loud the bed sounds right
        now on a small speaker (each layer's gain times its level, the low notes discounted by a
        2nd-order high-pass at sparkle_bed_hz), so it sits the same distance below the bed in every state."""
        cands = [f for f in self.sparkle_notes if f != self.last_spark] or self.sparkle_notes
        f = self.last_spark = float(self.rng_spark.choice(cands))
        hz = np.array([layer[-1].f for layer in self.notes])
        heard = np.array(self.st["layer_gain"]) * self.levels / np.sqrt(1 + (self.st["sparkle_bed_hz"] / hz) ** 4)
        amp = float(np.sqrt(np.sum(heard ** 2)))
        self.voices.append((at, f, amp))
        lo, hi = self.sparkle_notes[0], self.sparkle_notes[-1]
        self.spark_seq += 1
        self.spark_amp, self.spark_pos = float(min(amp, 1.0)), float(np.log(f / lo) / np.log(hi / lo))

    def _render_voices(self, t0: np.ndarray) -> np.ndarray:
        """Sine tones: raised-cosine onset, then an exponential decay."""
        st = self.st
        att, tau = st["sparkle_attack"], st["sparkle_decay"]
        out = np.zeros(len(t0))
        alive = []
        for at, f, amp in self.voices:
            t = np.maximum(t0 - at, 0) / self.sr
            env = amp * (t0 >= at) * np.where(t < att, 0.5 - 0.5 * np.cos(np.pi * t / att), 1.0)
            out += env * np.exp(-np.maximum(t - att, 0.0) / tau) * np.sin(2 * np.pi * f * t)
            if t[-1] < att + tau * np.log(1 / SPARK_END):
                alive.append((at, f, amp))
        self.voices = alive
        return out * st["sparkle_gain"]

    # ---- the block -------------------------------------------------------

    def render(self, n: int, state: dict) -> np.ndarray:
        n = int(n)
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        state = state if isinstance(state, dict) else {}
        sr, m, st, d = self.sr, self.m, self.st, self.default
        g0 = self.g
        self.g += n
        k = np.arange(n)
        t0 = g0 + k                                   # absolute sample index

        volume = _num(state, "volume", d["volume"])
        vol = _toward(volume if self.volume is None else self.volume, volume, m["volume_tau"], n, sr)
        self.volume = float(vol[-1])
        needle = self.needle.run(_num(state, "awake_level", d["awake_level"]), k)
        if needle[0] == 0.0 and needle[-1] == 0.0:   # lifted and already silent: exact zeros
            if self.energy is not None:
                self._sleep()
            self.levels = [0.0] * self.n_layers
            while self.next_chord < self.g:          # harmony keeps its own time
                self._change_chord(self.next_chord, _num(state, "phase", d["phase"]), _num(state, "tone", d["tone"]))
            return np.zeros(n, dtype=np.float32)

        energy, phase = _num(state, "energy", d["energy"]), _num(state, "phase", d["phase"])
        tone = _num(state, "tone", d["tone"])
        if self.energy is None:
            self.energy, self.phase, self.tone = energy, phase, tone
        e = _toward(self.energy, energy, m["energy_tau"], n, sr)
        p = _toward(self.phase, phase, m["energy_tau"], n, sr)
        q = _toward(self.tone, tone, m["energy_tau"], n, sr)
        self.energy, self.phase, self.tone = float(e[-1]), float(p[-1]), float(q[-1])

        # events, each at its exact sample
        while self.next_chord < g0 + n:
            j = max(self.next_chord - g0, 0)
            self._change_chord(self.next_chord, p[j], q[j])
        if not bool(state.get("sparkle", d["sparkle"])):
            self.next_spark = None                   # tails already sounding ring out
        else:
            if self.next_spark is None:
                self.next_spark = g0 + self._spark_gap(e[0], p[0])
            while self.next_spark < g0 + n:
                j = self.next_spark - g0
                self._spark(self.next_spark)
                self.next_spark += self._spark_gap(e[j], p[j])

        # which layers sound. Layer 0 always; of the others a share u, more with energy, fewer late.
        # Each one follows its own slow path and sounds while that path is above a threshold set by u;
        # late in the day the paths give way to a fixed order, so night keeps the same two notes.
        t = t0 / sr
        density = m["layers_base"] + m["layers_span"] * e * (1 - m["layers_phase"] * p)
        u = np.clip((density - 1) / (self.n_layers - 1), 0, 1)
        hz = np.array(m["wander_hz"])[:, :, None]                 # layers 1.., two slow sines each
        own = 0.5 * np.sin(2 * np.pi * hz * t + self.wander_phase[1:, :, None]).sum(1)
        rank = np.linspace(1, -1, self.n_layers - 1)[:, None]
        width = m["layer_width"]
        score = own * (1 - p) + rank * p
        target = _smoothstep((score - (1 + width / 2) * (1 - 2 * u)) / width + 0.5)
        best_other = np.stack([np.delete(score, i, 0).max(0) for i in range(len(score))])
        target = np.maximum(target, _smoothstep((score - best_other) / width + 0.5))   # never fewer than two notes
        fade = np.empty((self.n_layers, n))
        fade[0] = _toward(self.fade[0], 1.0, m["foundation_tau"], n, sr)   # first in, last out
        c = np.exp(-1 / (m["layer_tau"] * sr))
        fade[1:], _ = lfilter([1 - c], [1, -c], target, axis=1, zi=c * self.fade[1:, None])
        self.fade = fade[:, -1].copy()
        # hold loudness while layers trade places: scale to the power the share u would give on average
        lg2 = np.array(st["layer_gain"])[:, None] ** 2
        hold = np.sqrt((lg2[0] + u * lg2[1:].sum()) / np.maximum((lg2 * fade ** 2).sum(0), 1e-6))
        fade = fade * np.clip(hold, *m["layer_hold"])
        dyn = (m["gain_floor"] + (1 - m["gain_floor"]) * e) * (1 - m["gain_phase"] * p)
        depth = m["swell_depth"] * e * (1 - p)
        bright = np.clip(m["bright_floor"] + m["bright_energy"] * e - m["bright_phase"] * p + m["bright_tone"] * (q - 0.5), 0, 1)
        swell_hz = np.array(m["swell_hz"])[:, None]
        swell = 1 - depth * (0.5 - 0.5 * np.cos(2 * np.pi * swell_hz * t + 1.9 * np.arange(self.n_layers)[:, None]))
        level = fade * swell * dyn                   # what the screen draws, per layer
        self.levels = level[:, -1].tolist()

        # every sounding oscillator, read in one go
        rows, ph, inc, weights = [], [], [], []
        xfade = m["xfade_seconds"] * sr
        mix = st["detune_mix"]
        for i, held in enumerate(self.notes):
            if level[i].max() >= SILENT:
                gains = [1.0]
                if len(held) == 2:                   # equal-power crossfade
                    x = np.clip((t0 - held[-1].start) / xfade, 0, 1)
                    gains = [np.cos(np.pi / 2 * x), np.sin(np.pi / 2 * x)]
                for note, gain in zip(held, gains):
                    w = st["layer_gain"][i] * note.gain / (1 + mix) * level[i] * gain
                    rows += [note.row, 0]            # row 0 of the bank is the plain sine
                    ph.append((note.ph + note.inc * g0) % 1.0)
                    inc.append(note.inc)
                    weights += [w, w * mix]
            if len(held) == 2 and self.g - held[-1].start >= xfade:
                self.notes[i] = held[-1:]            # the crossfade is over
        dry, beds = np.zeros(n), np.zeros(n)
        if rows:
            cyc = np.concatenate(ph)[:, None] + np.concatenate(inc)[:, None] * k
            cyc -= np.floor(cyc)                     # wrap to [0, 1); much faster than %
            base, lift = self.bank.read(np.array(rows), cyc)
            w = np.array(weights, dtype=np.float32)
            dry = (w * base).sum(0) + bright * (w * lift).sum(0)
            # what the bed sends to the reverb: only the beating sines, at full layer weight.
            # They sit a fraction of a hertz off the main tones, so the reverb's response at a
            # given pitch cannot lock in phase with the dry sound and turn into a fixed EQ.
            beds = (w[1::2] * base[1::2]).sum(0) / mix if mix > 0 else 0.0

        spark = self._render_voices(t0) if self.voices else 0.0
        r = st["reverb"]
        wet = self.reverb.process(r["send"] * beds + r["sparkle_send"] * spark, g0)
        out = (dry + spark + r["wet"] * wet) * m["mix_gain"]

        # needle: even in decibels over the whole swing, with a short taper to exact silence
        gain = 10 ** (-m["needle_range_db"] * (1 - needle) / 20) * _smoothstep(needle / m["needle_tail"])
        return self._limit(out * vol ** 2 * gain).astype(np.float32)

    def _limit(self, x: np.ndarray) -> np.ndarray:
        """A safety net, not part of the sound: transparent below the knee, then a tanh
        shoulder that approaches the ceiling and never passes it."""
        knee, ceil = self.m["limit_knee"], self.m["limit_ceiling"]
        over = np.abs(x) > knee
        if over.any():
            x = x.copy()
            x[over] = np.sign(x[over]) * (knee + (ceil - knee) * np.tanh((np.abs(x[over]) - knee) / (ceil - knee)))
        return x

    def layers(self) -> dict:
        return {
            "levels": [round(min(max(v, 0.0), 1.0), 4) for v in self.levels],
            "tint": float(self.st["tints"][self.chord]),
            "spark_seq": self.spark_seq,
            "spark_amp": round(self.spark_amp, 4),
            "spark_pos": round(self.spark_pos, 4),
        }
