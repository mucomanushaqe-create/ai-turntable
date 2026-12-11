"""The light engine: a round window with one body of light on a black ground.

Pure computation. No window, file, network or clock: time only advances by `dt`.
The messages it reads are in MESSAGES.md §3, the interface in §5. The look is the one agreed in
out/blobs/blobs_look_six.py; this file is that field, vectorised and made for a Pi. 30 fps there is the target, not measured.

How a frame is made
  1. Two numbers rule the picture: arousal a (the state's `energy`) and valence v (its `tone`),
     both smoothed. They give four shares: 明快 a*v, 安宁 (1-a)*v, 低沉 (1-a)(1-v), 紧绷 a*(1-v).
     A share is the size of that colour's mass. v sets how bright the whole body is, a how far it
     spreads and how fast it moves.
  2. On a small square grid, each mass is a soft, lobed gaussian on its own slow path. Their light
     adds up (1 - exp(-density * sum)), may flood out to the rim when the body is spread wide, and is
     blurred a little. Where the masses overlap their colours are mixed in OKLab, so the overlaps are
     long gradients, and where hues cancel the mix goes pale instead of grey.
  3. The music layers do not move the masses. Each layer breathes its own mass: that mass's light is
     scaled by 1 - breath_depth * (1 - level) before it is added, so a louder layer only ever
     brightens and swells its own mass, never darkens a pixel and never changes a hue.
  4. Night (phase toward 1) shrinks the body, dims it and slows it down. The needle drop (awake_level)
     reveals the light outward from the centre. Sparks brighten a small patch for a moment.
  5. The linear-light grid goes through the sRGB curve into 8 bits, is scaled smoothly up to `size`,
     multiplied by the circle mask and, optionally, blurred to imitate the frosted acrylic.
"""

import math

import numpy as np
import pygame
from scipy import ndimage

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))  # spreads successive sparks around the disc
LUT_SIZE = 4096                              # the sRGB table is indexed by sqrt(light), to keep the dark end fine
MELT_TRUNCATE = 2.5                          # half-width of the colour blur in sigmas (the prototype's choice)
FOG_TRUNCATE = 4.0                           # the same for the brightness blur (scipy's default)

# OKLab (Björn Ottosson): linear sRGB -> LMS, and cube-rooted LMS -> Lab. Physical constants.
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
               [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])
M1I, M2I = (np.linalg.inv(m).astype(np.float32) for m in (M1, M2))


def _smooth(x):
    """Smoothstep: 0 below 0, 1 above 1, an S-curve between. A scalar gives a Python float, so it
    does not promote the float32 arrays it is multiplied with."""
    x = np.clip(x, 0.0, 1.0)
    x = x * x * (3.0 - 2.0 * x)
    return float(x) if np.ndim(x) == 0 else x


def _number(value):
    """`value` as a float if it is a finite int or float, else None (nan, inf, a string, a bool, an int too big for a float)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            value = float(value)
        except OverflowError:
            return None
        if math.isfinite(value):
            return value
    return None


def _unit(value, default):
    """`value` as a number clamped to 0…1; `default` if it is not a usable number."""
    value = _number(value)
    return default if value is None else min(max(value, 0.0), 1.0)


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _oklab(colour):
    """'#RRGGBB' to OKLab (L, a, b)."""
    rgb = np.array([int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return M2 @ np.cbrt(M1 @ _srgb_to_linear(rgb))


def _blur_matrix(n, sigma, truncate):
    """The n x n matrix that blurs along one axis like scipy's gaussian_filter1d(mode="nearest"):
    `K @ x` blurs the rows of x, `x @ K.T` its columns. A matrix product is much faster than the
    filter on the grids used here, and the kernel's width can change every frame."""
    radius = int(truncate * sigma + 0.5)
    if radius < 1:
        return np.eye(n, dtype=np.float32)
    offset = np.arange(-radius, radius + 1)
    weight = np.exp(-0.5 * (offset / sigma) ** 2)
    weight /= weight.sum()
    rows = np.repeat(np.arange(n), len(offset))
    cols = np.clip(np.arange(n)[:, None] + offset, 0, n - 1).ravel()      # past the edge: the edge value
    return np.bincount(rows * n + cols, np.tile(weight, n), n * n).reshape(n, n).astype(np.float32)


def _grey_surface(grey):
    """A float image 0…1 as a surface that frames can be multiplied by."""
    rgbx = np.repeat(np.round(grey * 255).astype(np.uint8)[:, :, None], 4, axis=2)
    return pygame.image.frombuffer(rgbx.tobytes(), grey.shape[::-1], "RGBX")


def _pow(x, power):
    """x ** power for x >= 0: through exp and log, which numpy does several times faster than pow."""
    return np.exp(power * np.log(np.maximum(x, 1e-30)))


def _col(x):
    """A per-mass array as (4, 1, 1) float32, to broadcast over the grid."""
    return np.asarray(x, np.float32)[:, None, None]


class LightEngine:
    def __init__(self, cfg: dict, size: int, seed: int = 0, bleed: float = 0.0):
        # bleed: extra radius past the hole's rim, as a fraction of the hole radius. The drawn disc
        # (size px across) covers disc units out to 1 + bleed; the rim sits at size / 2 / (1 + bleed).
        ok = isinstance(bleed, (int, float, np.floating)) and not isinstance(bleed, bool) and math.isfinite(bleed)
        # 1.0 is a sanity bound, not a tunable: a ring as wide as the hole's radius is already absurd.
        self.bleed = bleed = min(max(float(bleed), 0.0), 1.0) if ok else 0.0
        self.p = p = cfg["light"]
        self.look = k = cfg["styles"][cfg["state"]["style"]]["light"]
        self.size = size
        self.pace = p["pace"]
        self.layer_of = np.array(k["layer_of"])                  # music layer bound to each mass
        self.mass_of = np.argsort(self.layer_of)                 # mass bound to each music layer

        # The small grid, in disc units (centre 0, hole rim 1, drawn edge 1 + bleed), which the blur
        # widths and the sparks use; and in window units (the prototype's), which the composition uses.
        # The window is fixed to the hole (rim), so a wider bleed shows more of it and the hole's picture stays.
        n = self.n = p["field_res"]
        self.cell = 2 * (1 + bleed) / max(n - 1, 1)              # disc units per grid cell
        axis = (np.linspace(-1, 1, n) * (1 + bleed)).astype(np.float32)
        self.x, self.y = np.meshgrid(axis, axis)
        self.rho = np.hypot(self.x, self.y)
        self.px, self.py = self.x * np.float32(k["rim"]), self.y * np.float32(k["rim"])
        # Radius the needle-drop front is measured against: the bleed ring counts as the rim, so it lights with it.
        self.reach = self.rho - np.clip(self.rho - 1, 0, bleed) if bleed else self.rho
        self.fog_blur = _blur_matrix(n, k["fog"] / self.cell, FOG_TRUNCATE)

        # The composition, drawn in this order from one generator (the prototype's order).
        rng = np.random.default_rng(k["seed"] + seed)
        tau = 2 * math.pi
        waves = [(rng.uniform(*k["wave_freq"]), rng.uniform(0, tau), rng.uniform(0, tau), rng.uniform(*k["wave_pace"]))
                 for _ in range(k["waves"])]
        self.path_pace = rng.uniform(*k["path_pace"], (4, 2, 2))
        self.path_phase = rng.uniform(0, tau, (4, 2, 2))
        self.breath_pace = rng.uniform(*k["breath_pace"], 4)
        self.breath_phase = rng.uniform(0, tau, 4)
        self.turn_rate = rng.uniform(*k["turn_rate"], 4) * np.array(k["turn_sign"])
        self.turn_phase = rng.uniform(0, tau, 4)
        self.squash_pace = rng.uniform(*k["squash_pace"], 4)
        self.lobe_phase = rng.uniform(0, tau, (4, 2))
        self.lobe_pace = rng.uniform(*k["lobe_pace"], (4, 2)) * rng.choice([-1, 1], (4, 2))
        # Each wave is sin(wave_base / body size + phase + rate * time) on the grid.
        self.wave_base = np.stack([f * math.pi * (self.px * math.cos(d) + self.py * math.sin(d)) for f, d, _, _ in waves])
        self.wave_phase = np.array([ph for _, _, ph, _ in waves])[:, None, None]
        self.wave_rate = np.array([pace * k["wave_time"] for *_, pace in waves])[:, None, None]

        # The four colours, in OKLab, and the homes of the masses.
        self.labs = np.stack([_oklab(c) for c in k["colours"]]).astype(np.float32)
        self.chroma = np.hypot(self.labs[:, 1], self.labs[:, 2])
        self.hold_own = (self.chroma.max() / self.chroma) ** k["hold_own"]    # a pale colour is drowned by a vivid one: give it more say
        homes = np.array(k["homes"], float)
        self.homes = homes / np.linalg.norm(homes, axis=1, keepdims=True)

        # sRGB curve as a table indexed by sqrt(linear light): clipped at 1, no shoulder.
        self.lut = np.round(255 * _linear_to_srgb(np.linspace(0, 1, LUT_SIZE) ** 2)).astype(np.uint8)

        # Full size: the circle mask as a surface to multiply frames by.
        scale = size / (2 * cfg["screen"]["circle_r"] * (1 + bleed))        # frame pixels per screen pixel
        c = np.arange(size) + 0.5 - size / 2
        mask = np.clip(size / 2 - 1 - np.hypot(*np.meshgrid(c, c)), 0.0, 1.0)   # 0 from the rim outward
        self.inside = mask > 0
        self.mask_surface = _grey_surface(mask)
        self.reveal_full = self._reveal(1.0)                  # awake_level 1, the usual case: worked out once
        self.small = np.zeros((n, n, 4), np.uint8)
        self.big = pygame.image.frombuffer(bytearray(size * size * 4), (size, size), "RGBX")
        self.blur_sigma = p["acrylic_blur_mm"] * p["px_per_mm"] * scale

        self.time = k["start_time"]     # morph time
        self.energy = self.phase = self.tone = self.levels = None    # smoothed inputs
        self.spark_seq = None
        self.sparks = []                # [x, y, amplitude, age]
        self.terms = np.zeros((4, n, n), np.float32)    # each mass's light as of the last frame, by mass

    # ------------------------------------------------------------------ inputs

    def _follow(self, current, target, dt, tau):
        """One step of exponential smoothing. The first value is taken as it comes."""
        if current is None:
            return target
        return current + (target - current) * (1 - math.exp(-dt / max(tau, 1e-6)))

    def _read(self, dt, state, layers):
        """Smooth the incoming values and note a new spark."""
        p = self.p
        self.energy = self._follow(self.energy, _unit(state.get("energy"), p["default_energy"]), dt, p["state_tau"])
        self.phase = self._follow(self.phase, _unit(state.get("phase"), 0.0), dt, p["state_tau"])
        self.tone = self._follow(self.tone, _unit(state.get("tone"), p["default_tone"]), dt, p["state_tau"])

        levels = np.full(4, p["default_level"])
        given = layers.get("levels")
        if isinstance(given, (list, tuple)):
            for i, value in enumerate(given[:4]):
                levels[i] = _unit(value, levels[i])
        self.levels = self._follow(self.levels, levels, dt, p["level_tau"])

        seq = _number(layers.get("spark_seq"))
        if seq is not None:
            if self.spark_seq is not None and seq != self.spark_seq:
                low, high = p["spark_radius"]
                radius = min(self._body_scale() / self.look["rim"], 1.0) * (low + (high - low) * _unit(layers.get("spark_pos"), 0.5))
                turn = math.fmod(seq, 2 ** 20) * GOLDEN_ANGLE    # fmod: a huge seq must not turn into cos(inf)
                self.sparks.append([radius * math.cos(turn), radius * math.sin(turn),
                                    _unit(layers.get("spark_amp"), 0.5), 0.0])
                self.sparks = self.sparks[-p["spark_max"]:]
            self.spark_seq = seq

    def _dusk(self):
        """1 through the day, falling to 0 over the last stretch before sleep."""
        night_from = self.look["night_from"]
        return 1 - _smooth((self.phase - night_from) / (1 - night_from))

    def _night(self, key, dusk):
        """A look setting's factor: 1 by day, `night_<key>` at the end of the night."""
        low = self.look["night_" + key]
        return low + (1 - low) * dusk

    def _body_scale(self):
        """Size of the body now (window half-side = 1). Divide by `rim` for disc units."""
        return self._scale(self._fill(self.energy, self.tone, self._dusk()))

    def _fill(self, a, v, dusk):
        """How far the light spreads: more with arousal, held back at low valence, less at night."""
        k = self.look
        lo, hi = k["fill"]
        hold = k["fill_hold"] + (1 - k["fill_hold"]) * _smooth(v / k["full_from"])
        return (lo + (hi - lo) * a) * hold * self._night("fill", dusk)

    def _scale(self, fill):
        lo, hi = self.look["scale"]
        return lo + (hi - lo) * fill

    # ------------------------------------------------------------------ the picture

    def _field(self, t, a, v, breath, dusk):
        """The body of light on the grid at morph time t, arousal a, valence v. `breath` is each mass's
        light factor (4 numbers), `dusk` 1 by day. Returns (linear-light RGB (3, n, n), each mass's light (4, n, n))."""
        k, n = self.look, self.n
        w = np.array([a * v, (1 - a) * v, (1 - a) * (1 - v), a * (1 - v)])      # the four shares
        fill = self._fill(a, v, dusk)
        scale = self._scale(fill)
        light = k["brightness"][0] + (k["brightness"][1] - k["brightness"][0]) * float(_smooth(v / k["full_from"]))
        light *= self._night("light", dusk)

        # Slow waves push the outlines about.
        s = np.sin(self.wave_base * np.float32(1 / scale) + np.fmod(self.wave_phase + t * self.wave_rate, 2 * math.pi).astype(np.float32))
        wx, wy = (k["warp"] / k["warp_norm"]) * s[1::2].sum(0), (k["warp"] / k["warp_norm"]) * s[0::2].sum(0)
        qx, qy = self.px / scale + wx, self.py / scale + wy

        # Where each mass sits (the heaviest nearest the middle, light ones roaming more) and how big it is.
        home = self.homes * (k["home"] * (1 - k["home_pull"] * w))[:, None]
        amp2, pace2 = k["path_second"]
        path = (np.sin(self.path_pace[:, :, 0] * t + self.path_phase[:, :, 0])
                + amp2 * np.sin(self.path_pace[:, :, 1] * pace2 * t + self.path_phase[:, :, 1])) / (1 + amp2)
        c = home + k["roam"] * (1 - k["roam_pull"] * w)[:, None] * path
        c = c - k["centre_pull"] * (w[:, None] * c).sum(0)               # the body as a whole stays in the middle
        radius = (k["r_min"] + (k["r_max"] - k["r_min"]) * np.sqrt(w)) * (1 + k["breathe"] * np.sin(self.breath_pace * t + self.breath_phase))
        amp = _smooth(w / k["seen_from"])                                # a tiny share fades out

        # Each mass: a gaussian on a lobed, stretched, slowly turning outline. The lobes are sin(2θ + φ) / 2 +
        # sin(3θ + ψ) / 3 with θ the angle around the mass's centre; cos θ and sin θ come straight from the
        # offsets, which is exact and much cheaper than an arctan2 and two sines.
        dx, dy = qx - _col(c[:, 0]), qy - _col(c[:, 1])
        turn = self.turn_phase + self.turn_rate * t
        cos, sin = _col(np.cos(turn)), _col(np.sin(turn))
        stretch = _col(1 + k["squash"] * np.sin(self.squash_pace * t + self.turn_phase * 2))
        along = (dx * cos + dy * sin) / stretch
        across = (dy * cos - dx * sin) * stretch
        r2 = along * along + across * across
        inverse = 1 / np.sqrt(r2 + 1e-12)
        cos1, sin1 = along * inverse, across * inverse
        cos2, sin2 = cos1 * cos1 - sin1 * sin1, 2 * cos1 * sin1
        cos3, sin3 = cos2 * cos1 - sin2 * sin1, sin2 * cos1 + cos2 * sin1
        phase = self.lobe_phase + t * self.lobe_pace
        lobes = (sin2 * _col(np.cos(phase[:, 0])) + cos2 * _col(np.sin(phase[:, 0]))) / 2             + (sin3 * _col(np.cos(phase[:, 1])) + cos3 * _col(np.sin(phase[:, 1]))) / 3
        d2 = r2 / _col(radius ** 2) * (1 + k["lobe"] * lobes) ** 2
        terms = _col(amp) * np.exp(-k["sharp"] * d2)                     # each mass's light, 0…1
        total = (np.asarray(breath, np.float32) @ terms.reshape(4, -1)).reshape(n, n)

        # Colour: every colour is present everywhere, most near its own mass; the weights are blurred.
        own = amp * self.hold_own
        presence = (_col(own * (w / w.max()) ** k["weigh"]) * _pow(1 + d2 / k["reach"], -k["tail"])
                    + _col(own * k["everywhere"] * w / w.max()))
        norm = presence / (presence.sum(0) + 1e-9)
        blur = _blur_matrix(n, k["melt"] / self.cell * scale, MELT_TRUNCATE)
        norm = blur @ norm @ blur.T
        # Lean the weights toward the leading colour (still smooth, so no line), so the long
        # gradients run between colours and not through a wide grey.
        lead = _pow(norm, k["lead"])
        lead /= lead.sum(0) + 1e-9
        norm = norm + k["lead_mix"] * (lead - norm)
        norm = norm.reshape(4, -1)
        colour = (self.labs.T @ norm).reshape(3, n, n)                   # OKLab: L, a, b
        want = (self.chroma @ norm).reshape(n, n)
        have = np.hypot(colour[1], colour[2])
        below = k["pale_below"]
        full = _smooth((have - below[0]) / (below[1] - below[0]))        # 0 where the hues cancel: stay pale there
        colour[1:] *= 1 + k["keep_chroma"] * (want / np.maximum(have, k["chroma_floor"]) - 1) * full
        colour[0] += k["pale_lift"] * (1 - full)

        # Brightness: the masses' light, and past `flood_from` a flood out to the rim.
        body = 1 - np.exp(-k["density"] * total)
        flood_r = k["flood_r"] * _smooth((fill - k["flood_from"]) / (1 - k["flood_from"]))
        if flood_r > 0:
            flood = k["flood_level"] * _smooth((flood_r - np.hypot(self.px + wx * scale, self.py + wy * scale)) / k["flood_soft"])
            body = 1 - (1 - body) * (1 - flood)
        bright = _pow(self.fog_blur @ body @ self.fog_blur.T, k["glow"])
        lms = M2I @ colour.reshape(3, -1)
        rgb = (M1I @ (lms * lms * lms)).reshape(3, n, n)
        return np.maximum(rgb, 0) * (bright * light), terms

    # ------------------------------------------------------------------ frame

    def render(self, dt: float, state: dict, layers: dict | None) -> np.ndarray:
        p, k = self.p, self.look
        dt = _number(dt)
        dt = dt if dt is not None and dt > 0 else 0.0
        state = state if isinstance(state, dict) else {}
        self._read(dt, state, layers if isinstance(layers, dict) else {})
        dusk = self._dusk()
        lo, hi = k["speed"]
        self.time += dt * self.pace * (lo + (hi - lo) * self.energy) * self._night("speed", dusk)
        for spark in self.sparks:
            spark[3] += dt
        self.sparks = [s for s in self.sparks if s[3] < p["spark_life"]]

        awake = _unit(state.get("awake_level"), _unit(state.get("awake"), 1.0))
        if awake <= 0:
            self.terms.fill(0)
            return np.zeros((self.size, self.size, 3), np.uint8)

        breath = 1 - k["breath_depth"] * (1 - self.levels[self.layer_of])
        rgb, terms = self._field(self.time, self.energy, self.tone, breath, dusk)
        # Needle drop: light spreads outward from the centre as awake_level rises.
        reveal = self.reveal_full if awake >= 1 else self._reveal(awake)
        rgb *= reveal
        self.terms = terms * (_col(breath) * reveal)
        for x, y, amp, age in self.sparks:
            pulse = (1 - math.exp(-age / p["spark_attack"])) * math.exp(-age / p["spark_decay"])
            glow = np.exp(-((self.x - x) ** 2 + (self.y - y) ** 2) / (2 * p["spark_size"] ** 2))
            rgb *= 1 + p["spark_gain"] * amp * pulse * glow

        index = np.minimum(np.sqrt(rgb) * (LUT_SIZE - 1) + 0.5, LUT_SIZE - 1).astype(np.uint16)
        self.small[:, :, :3] = self.lut[index].transpose(1, 2, 0)
        pygame.transform.smoothscale(pygame.image.frombuffer(self.small, (self.n, self.n), "RGBX"),
                                     (self.size, self.size), self.big)
        self.big.blit(self.mask_surface, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        if state.get("acrylic"):
            self._acrylic()
        frame = np.frombuffer(pygame.image.tobytes(self.big, "RGB"), np.uint8)
        return frame.reshape(self.size, self.size, 3).copy()

    def _reveal(self, awake):
        """How far the needle drop has lit each cell: 1 behind the front, 0 ahead of it."""
        soft = self.p["wake_softness"]
        return _smooth((awake * (1 + soft) - self.reach) / soft)

    def layer_field(self, i: int) -> np.ndarray:
        """The light of the mass bound to music layer i, as of the last frame: breathing and the needle drop included."""
        field = ndimage.zoom(self.terms[self.mass_of[i]], self.size / self.n, order=1, grid_mode=True, mode="nearest")
        return np.clip(field, 0, 1) * self.inside

    def _acrylic(self):
        """Blur the frame the way frosted acrylic would: three box blurs at half size."""
        half = (self.size // 2, self.size // 2)
        radius = max(1, round(self.blur_sigma / 2 - 0.45))    # three boxes of radius r ≈ a gaussian of σ r + 0.45
        soft = pygame.transform.smoothscale(self.big, half)
        for _ in range(3):
            soft = pygame.transform.box_blur(soft, radius)
        pygame.transform.smoothscale(soft, (self.size, self.size), self.big)
        self.big.blit(self.mask_surface, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
