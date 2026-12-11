"""cppn engine: the three numbers (pleasure P, arousal A, dominance D, each -1..1) -> one pattern network ->
a round picture and, read along circles, the sound. Pure computation, like the team's engines.

Sources for every value (the report's "Where every value comes from" has the full list):
- network: a compositional pattern-producing network (CPPN, Stanley 2007); colour in OKLab
- picture brightness and colourfulness from P, A, D: Valdez & Mehrabian (1994)
- chords, layer loudness (ITU-R BS.1770 K-weighting), layer gains: the team's music engine and config
- the function table, measured by the object on its own output ("self-listening"):
    arousal   = how bright the function sounds (spectral centroid; Juslin & Laukka 2003: brightness ~ arousal)
    pleasure  = how curved rather than angular its shape is (Bar & Neta 2006: people prefer curved shapes)
    dominance = how steady and predictable it is (a hypothesis extending the steadier-voice cue)
- everything random starts inside fixed knob ranges; learning.py changes it from how the room responds.
"""

from fractions import Fraction

import numpy as np
from scipy.signal import lfilter

try:
    import vnoise
    _NOISE = vnoise.Noise()
except Exception:            # without the package, a smooth stand-in noise keeps the engine working
    _NOISE = None


def _noise1(z):
    if _NOISE is not None:
        return 2 * np.asarray(_NOISE.noise1((2 * z).ravel(), octaves=5, persistence=.1, lacunarity=10)).reshape(z.shape)
    i = np.floor(4 * z); f = 4 * z - i; s = f * f * (3 - 2 * f)
    h = lambda k: (np.sin(k * 127.1 + 311.7) * 43758.5453) % 1.0 * 2 - 1
    return h(i) * (1 - s) + h(i + 1) * s


# ---------------------------------------------------------------- functions, inputs, knob mapping
FNS = {
    "tanh": lambda z: np.tanh(z),
    "cos": lambda z: np.cos(3 * z),
    "relu": lambda z: np.clip(np.where(z > 0, 2 * z, .5 * z), -4, 4) / 3,
    "gaussian": lambda z: np.exp(-(2 * z) ** 2),
    "sawtooth": lambda z: (z % 1.0) * 2 - 1,
    "stacked sines": lambda z: sum(2 / (2 * i) ** 2 * np.sin(i * i * z * 5) for i in range(1, 7)),
    "noise": _noise1,
    "bimodal": lambda z: np.maximum(np.clip(1 - 1.2 * np.abs(z - 1.2), -1, 1), np.clip(1 - 1.2 * np.abs(z + 1.2), -1, 1)),
}
NAMES = list(FNS)
NI, NH = 5, 9


def weight_mapping(raw, rng=5.0):
    n = (raw - 511.5) / 511.5
    return np.sign(n) * (np.exp(np.abs(n) * 3) - 1) / (np.exp(3) - 1) * rng


def generalized_radial(x, y, fr, wr):
    r = np.hypot(x, y)
    return np.sin(r * 2 ** ((fr / 1023) * 4.5)) * np.exp(-r * ((wr / 1023) * 3 + .5))


def spiral_symmetry(x, y, nr, sr):
    n = np.round((nr / 1023) * 7 + 2); sp = np.tanh((sr / 1023) * 5) * 3
    th = np.arctan2(y, x); r = np.hypot(x, y) / np.sqrt(2)
    return np.sin(np.mod(th, 2 * np.pi / n) * n + sp * r)


def rotated_abs(x, y, rr, gr):
    rot = np.deg2rad((rr / 1023) * 180 - 90); g = (gr / 1023) * 10
    return np.abs((x * np.cos(rot) + y * np.sin(rot)) * g) * 2 - 1


def angular_sinusoid(x, y, pr, ar):
    return np.sin(np.arctan2(y, x) + (pr / 1023) * 2 * np.pi) * ((ar / 1023) + 0.4)


def grid(x, y, fr, ar):
    freq = 3 + (fr / 1023) * 20; alpha = ar / 1023; xs, ys = x * .25, y * .25
    return (np.sin(np.pi * xs * freq + ((1 - alpha) + alpha * np.sin(9 * ys)))
            * np.sin(np.pi * ys * freq + ((1 - alpha) + alpha * np.sin(9 * xs))))


ORGANIC_SPACING = [None]     # set by run(): sample spacing in input coordinates, to drop octaves finer than a sample


def organic(x, y, fr, dr):
    freq = .15 + (fr / 1023) * 1.5; pers = .05 + (dr / 1023) * .9
    if _NOISE is None:
        return np.sin(3 * freq * x) * np.cos(3 * freq * y)
    sp = ORGANIC_SPACING[0]
    octaves = 5 if sp is None else int(max(1, min(5, np.floor(np.log2(0.5 / (freq * sp))) + 1)))
    n = np.asarray(_NOISE.noise2(x * freq, y * freq, octaves=octaves, persistence=pers, lacunarity=2.0, grid_mode=False))
    return np.clip(n * 1.6, -1, 1)


# The eight input patterns. Every input slot blends them.
INPUTS = {
    "x": lambda x, y, p1, p2: x,
    "y": lambda x, y, p1, p2: y,
    "symmetry": rotated_abs,
    "radial": generalized_radial,
    "angular": angular_sinusoid,
    "grid": grid,
    "spiral": spiral_symmetry,
    "organic": organic,
}
IN_NAMES = list(INPUTS)


def self_look() -> np.ndarray:
    """8 x 3 table (P, A, D) for the input patterns, measured on the disc with middle knob settings:
    P = curved rather than creased (Bar & Neta 2006), A = amount of detail, D = regular, repeating structure."""
    g = np.linspace(-1, 1, 128); x, y = np.meshgrid(g, g); m = np.hypot(x, y) <= 1
    crease, detail, regular = [], [], []
    for name in IN_NAMES:
        f = INPUTS[name](x * 2, y * 2, 511.5, 511.5)              # unmasked: no false edge at the rim
        f = (f - f[m].mean()) / (f[m].std() + 1e-9)
        gy, gx = np.gradient(f); gm = np.hypot(gx, gy)[np.hypot(x, y) <= .9]
        f = f * m
        crease.append(np.sort(gm)[-max(len(gm) // 100, 1):].sum() / (gm.sum() + 1e-12))
        detail.append(gm.mean())
        S = np.abs(np.fft.fft2(f)) ** 2; S = np.sort(S.ravel())[::-1]
        regular.append(S[:max(len(S) // 100, 1)].sum() / S.sum())
    return np.column_stack([-_z(crease), _z(np.log(np.array(detail) + 1e-9)), _z(regular)])


# ---------------------------------------------------------------- band limiting
# A wiggle faster than the sample spacing cannot be shown: it turns into speckle on screen and harsh aliasing in
# sound. `limit` is the fastest angular frequency (radians per unit of z) the samples can carry at each point;
# components faster than that are faded out smoothly. None = no limit (the functions as defined above).
def _fade(freq, limit):
    return 1.0 if limit is None else 1.0 / (1.0 + (freq / limit) ** 4)


def _noise_limited(z, limit):
    if _NOISE is None or limit is None:
        return _noise1(z)
    out = np.zeros_like(z, dtype=float)
    for o in range(5):                                   # as in _noise1: octaves=5, persistence=.1, lacunarity=10
        f = 2 * 10 ** o
        a = .1 ** o * _fade(2 * np.pi * f, limit)
        if np.max(a) < 1e-4:
            break
        out += a * np.asarray(_NOISE.noise1((f * z).ravel(), octaves=1)).reshape(z.shape)
    return 2 * out


def apply(name, z, limit=None):
    if limit is None:
        return FNS[name](z)
    if name == "cos":
        return np.cos(3 * z) * _fade(3, limit)
    if name == "stacked sines":
        return sum(2 / (2 * i) ** 2 * np.sin(i * i * z * 5) * _fade(i * i * 5, limit) for i in range(1, 7))
    if name == "noise":
        return _noise_limited(z, limit)
    if name == "sawtooth":               # cliffs closer than a few samples blur toward the middle
        return FNS[name](z) * _fade(2 * np.pi * 4, limit)
    return FNS[name](z)


# ---------------------------------------------------------------- self-listening: the function table
def _z(v):
    v = np.asarray(v, float)
    return 0.8 * np.tanh((v - v.mean()) / (v.std() + 1e-9))


def self_listen() -> np.ndarray:
    """8 x 3 table (P, A, D), measured on the functions' own output; no person involved."""
    phi = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    zs = np.linspace(-3, 3, 6001)
    bright, angular, flat = [], [], []
    for f in NAMES:
        w = FNS[f](2.5 * np.sin(phi)); w = w - w.mean()                    # the sound of one cycle
        P = np.abs(np.fft.rfft(w))[1:200] ** 2; k = np.arange(1, 200)
        bright.append(np.log((P * k).sum() / (P.sum() + 1e-12) + 1e-9))
        c = FNS[f](zs)                                                     # the shape over z
        d2 = np.abs(np.diff(c, 2))
        top = np.sort(d2)[-max(len(d2) // 100, 1):].sum()                  # curvature packed into the sharpest 1%
        angular.append(top / (d2.sum() + 1e-12))                           #   = corners and cliffs
        y = FNS[f](np.arange(-3, 3, 0.05)); y = (y - y.mean()) / (y.std() + 1e-9)   # steadiness: how well the next
        X = np.column_stack([y[2:-1], y[1:-2], y[:-3]]); nxt = y[3:]                  # step is predicted from the last
        coef = np.linalg.lstsq(X, nxt, rcond=None)[0]                                 # three (unexplained share)
        flat.append((nxt - X @ coef).var() / nxt.var())
    return np.column_stack([-_z(angular), _z(bright), -_z(np.log(np.array(flat) + 1e-6))])


TABLE, IN_TABLE = self_listen(), self_look()


# ---------------------------------------------------------------- one object
def make_object(seed: int) -> dict:
    r = np.random.default_rng(seed); knob = lambda *s: r.uniform(0, 1023, s)
    return dict(in_knobs=knob(NI, len(IN_NAMES), 2), in_lean=r.normal(0, .5, (NI, len(IN_NAMES))), in_table=IN_TABLE.copy(),
                Win=weight_mapping(knob(NH, NI)), bias=np.linspace(-1, 1, NH),
                Whh=weight_mapping(knob(NH, NH)) * (r.random((NH, NH)) < .10), Wout=weight_mapping(knob(3, NH)),
                out_bias=np.zeros(3), lean=r.normal(0, .5, (NH, 8)), table=TABLE.copy())


STRENGTH, TEMP = 3.0, 1.0  # start values; learning.py lowers TEMP per object (explore, then settle)
MAX_STEP = 0.12           # most a node's sum may change between neighbouring samples (finest detail ~ several pixels)


def mixes(e, o):
    """Each node's share of the 8 functions: softmax of strength x (table . e) + leaning (+ an experiment's probe)."""
    s = o["lean"] + o.get("strength", STRENGTH) * (o["table"] @ np.asarray(e, float))[None, :] + o.get("probe", 0)
    w = np.exp((s - s.max(1, keepdims=True)) / o.get("temp", TEMP))
    return w / w.sum(1, keepdims=True)


def input_mixes(e, o):
    s = o["in_lean"] + o.get("strength", STRENGTH) * (o["in_table"] @ np.asarray(e, float))[None, :] + o.get("in_probe", 0)
    w = np.exp((s - s.max(1, keepdims=True)) / o.get("temp", TEMP))
    return w / w.sum(1, keepdims=True)


def run(e, o, x, y, spacing=None):
    """spacing: distance between neighbouring samples (screen units); given, fast wiggles are band-limited."""
    P, A, D = e
    zoom = 10 ** (-0.5 * A); k = o["in_knobs"]
    IM = input_mixes(e, o)
    def inputs(xx, yy):
        xi, yi = xx / zoom, yy / zoom
        return np.stack([sum(IM[i, j] * INPUTS[name](xi, yi, *k[i, j]) for j, name in enumerate(IN_NAMES) if IM[i, j] > 2e-3)
                         for i in range(NI)])
    M = mixes(e, o); slope = 2 ** (0.5 * A)
    ORGANIC_SPACING[0] = None if spacing is None else spacing / zoom
    W = np.triu(o["Whh"].T, 1).T                       # node-to-node cables flow one way: i feeds j only when i < j
    # Each node is computed once, in order, after the nodes that feed it (loops would never settle).
    if spacing is None:
        pre = np.tensordot(o["Win"], inputs(x, y), 1)
        h = np.zeros_like(pre)
        for n in range(NH):
            z = (pre[n] + W[n, :n] @ h[:n] + o["bias"][n]) * slope
            h[n] = sum(M[n, j] * FNS[f](z) for j, f in enumerate(NAMES) if M[n, j] > 2e-3)
    else:
        # Fit to the screen: also evaluate one sample to the right and one below, so each node knows how far its
        # sum moves between neighbouring samples. Our screen is only 64 (Pi) to 256 px
        # across, so a node whose sum moves more than MAX_STEP per sample is zoomed out until it fits, and wiggles
        # still faster than the samples can carry are faded (band limiting).
        pts = [(x, y), (x + spacing, y), (x, y + spacing)]
        pre = [np.tensordot(o["Win"], inputs(px, py), 1) for px, py in pts]
        h = [np.zeros_like(pre[0]) for _ in pts]
        for n in range(NH):
            z = [(pre[q][n] + W[n, :n] @ h[q][:n] + o["bias"][n]) * slope for q in range(3)]
            step = np.hypot(z[1] - z[0], z[2] - z[0]) + 1e-6
            fit = min(1.0, MAX_STEP / np.percentile(step, 90))
            mid = o["bias"][n] * slope                 # zoom out around the node's own centre
            z = [mid + (zz - mid) * fit for zz in z]
            limit = np.pi / (step * fit)
            for q in range(3):
                h[q][n] = sum(M[n, j] * apply(f, z[q], limit) for j, f in enumerate(NAMES) if M[n, j] > 2e-3)
        h = h[0]
    return (np.tensordot(o["Wout"], h, 1) + o["out_bias"][:, None]) * 2 ** (0.5 * D), M


# ---------------------------------------------------------------- colour (OKLab, steered by Valdez & Mehrabian)
VM = np.array([[.69, .22], [-.31, .60], [-.76, .32]])


def valdez_target(e):
    B, S = np.linalg.lstsq(VM, np.asarray(e, float), rcond=None)[0]
    return np.clip(.55 + .12 * B, .3, .8), np.clip(.105 + .025 * S, .07, .15)


def oklab(out, e, steer=True):
    L = .25 + .6 / (1 + np.exp(-out[0])); a = .35 * np.tanh(out[1]); b = .35 * np.tanh(out[2])
    if steer:
        tL, tC = valdez_target(e); L = np.clip(L - L.mean() + tL, 0, 1)
        C = np.hypot(a, b).mean() + 1e-9; f = (C + .95 * (tC - C)) / C; a, b = a * f, b * f
    return L, a, b


def _linear(L, a, b):
    l_ = L + .3963377774 * a + .2158037573 * b; m_ = L - .1055613458 * a - .0638541728 * b
    s_ = L - .0894841775 * a - 1.291485548 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return np.stack([4.0767416621 * l - 3.3077115913 * m + .2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - .3413193965 * s,
                     -.0041960863 * l - .7034186147 * m + 1.707614701 * s])


def to_srgb(L, a, b):
    """Out-of-range colours are pulled inward (less colourful, same lightness and hue) rather than clipped."""
    ok = lambda k: np.all((_linear(L, a * k, b * k) >= -1e-4) & (_linear(L, a * k, b * k) <= 1 + 1e-4), axis=0)
    lo, hi = np.zeros_like(L), np.ones_like(L); lo[ok(hi)] = 1
    for _ in range(14):
        mid = (lo + hi) / 2; g = ok(mid); lo = np.where(g, mid, lo); hi = np.where(g, hi, mid)
    rgb = np.clip(_linear(L, a * lo, b * lo), 0, 1)
    return np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)


def picture(e, o, n=256):
    """uint8 (n, n, 3): the round cover. Outside the circle is black."""
    g = np.linspace(-1, 1, n); x, y = np.meshgrid(g, g); m = np.hypot(x, y) <= 1
    out, _ = run(e, o, x[m], y[m], spacing=2 / n); L, a, b = oklab(out, e)
    img = np.zeros((n, n, 3)); img[m] = to_srgb(L, a, b).T
    return (img * 255).round().astype(np.uint8)


# ---------------------------------------------------------------- sound (the same network read along circles)
K = (([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]),
     ([1, -2, 1], [1, -1.99004745483398, .99007225036621]))
RADII = [.85, .65, .45, .25]


def groove(e, o, rad, n=2048):
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out, _ = run(e, o, rad * np.cos(phi), rad * np.sin(phi), spacing=2 * np.pi * rad / n)
    L, _, _ = oklab(out, e, steer=False)
    return np.fft.rfft(L - L.mean())


def wavetable(F, A, f0, sr):
    """Keep the picture's own wave shape; arousal only sets a ceiling on how many harmonics pass
    (3 when quiet, 24 when aroused), plus the Nyquist limit."""
    k = np.arange(len(F)); cap = 3 + 21 * (A + 1) / 2; top = int(min(len(F) - 1, 0.45 * sr / f0))
    G = F / (1 + (k / cap) ** 6); G[top + 1:] = 0; G[0] = 0
    w = np.fft.irfft(G, 2048)
    return w / (np.abs(w).max() + 1e-9)


def _chords(P, music_cfg, n):
    """The team's chords, nearest in brightness to pleasure first; then alternating among the two nearest."""
    tones = music_cfg["chord_tone"]
    order = sorted(range(len(tones)), key=lambda c: abs(tones[c] - (P + 1) / 2))
    return [order[i % 2] for i in range(n)]


def sound(e, o, music_cfg: dict, seconds=12.0, sr=48000, heart_bpm=None):
    """float32 mono. Each number has its own cue (Juslin & Laukka 2003 for the shared voice/music cues):
    arousal  -> brightness ceiling, loudness, swell speed (heart rate when there is one), how often the chord changes
    pleasure -> which of the team's chords; how fast neighbouring notes beat (slow = smooth, fast = rough; Plomp & Levelt 1965)
    dominance-> register and weight: an octave lower and fuller bass when in control, an octave higher and thinner when not"""
    P, A, D = e
    t = np.arange(int(sr * seconds)) / sr
    a01 = (A + 1) / 2
    gap = 12 - 8 * a01                                     # seconds per chord: 4 (aroused) to 12 (quiet)
    n_chords = int(np.ceil(seconds / gap)) + 1
    seq = _chords(P, music_cfg, n_chords)
    octave = 0.5 if D > 0.3 else (2.0 if D < -0.3 else 1.0)
    weight = [1 + .5 * D, 1 + .25 * D, 1 - .25 * D, 1 - .5 * D]
    beat = 0.3 + 5.7 * (1 - P) / 2                         # Hz
    rate = (heart_bpm * .95 / 60) if heart_bpm else 0.15 + 0.5 * a01
    swell = 1 + .25 * np.sin(2 * np.pi * rate * t)
    tables = [None] * 4
    out = np.zeros_like(t)
    xf = 1.5                                               # crossfade seconds between chords
    for c_i, chord in enumerate(seq):
        start = c_i * gap
        if start >= seconds:
            break
        env = np.clip((t - start + xf / 2) / xf, 0, 1) * np.clip((start + gap + xf / 2 - t) / xf, 0, 1)
        if c_i == 0:
            env = np.clip((start + gap + xf / 2 - t) / xf, 0, 1)
        live = env > 0
        hz = [music_cfg["tonic_hz"] * float(Fraction(r)) * octave for r in music_cfg["chords"][chord]]
        for layer, (f0, rad, lg) in enumerate(zip(hz, RADII, music_cfg["layer_gain"])):
            if tables[layer] is None:
                tables[layer] = groove(e, o, rad)
            tab = wavetable(tables[layer], A, f0, sr)
            tt = t[live]
            v = np.interp((f0 * tt * len(tab)) % len(tab), np.arange(len(tab)), tab)
            v2 = np.interp(((f0 + beat) * tt * len(tab)) % len(tab), np.arange(len(tab)), tab)
            v = 0.65 * v + 0.35 * v2
            kv = v.copy()
            for b, a in K:
                kv = lfilter(b, a, kv)
            out[live] += env[live] * lg * weight[layer] * v / (np.sqrt(np.mean(kv ** 2)) + 1e-9)
    loud = 0.35 + 0.3 * a01
    out = np.tanh(out * 0.25 * loud * 2) * swell / 1.25
    out *= np.minimum(1, t / 1.0) * np.minimum(1, (seconds - t) / 1.0)
    return out.astype(np.float32), seq[0]

