"""Look prototype, round five: separate colour masses again, deeper negative states, silkier overlaps. Not the engine.

Run from the player directory:  uv run python out/blobs/blobs_look_five.py   (--no-video skips the MP4)
Writes blobs_seven_r5.png, blobs_motion_r5.png and blobs_seven_r5.mp4 next to this file.

Structure is round three's (blobs_look_seven.py): four masses, each with its own place, size, outline and path.
Round four's "colours along one line" is gone. Kept from round four: brightness follows valence, the two deeper
colours, and fill held back at low valence.

A state is two numbers, arousal a and valence v. They give
  the four shares:  明快 a*v, 安宁 (1-a)*v, 低沉 (1-a)*(1-v), 紧绷 a*(1-v)   -> each mass's area
  light  (how bright the whole body is)   from v
  fill   (how far the light spreads)      from a, held back by low v
  speed  (how fast the masses travel and change shape) from a
"""

import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import blobs_look_dark as base
from blobs_look_dark import FPS, GRID, M1I, M2I, NAMES, PX, PY, SIZE, frame, oklab, smooth, text, to_surface, weights

HERE = Path(__file__).parent

COLOURS = ["#FFA928", "#9FE3D2", "#7F86D2", "#C93F63"]     # 明快, 安宁, 低沉, 紧绷
LABS = np.stack([oklab(c) for c in COLOURS])
CHROMA = np.hypot(LABS[:, 1], LABS[:, 2])

# name, the user's own word, arousal, valence
STATES = [("兴奋", "激动", 0.95, 0.75), ("愉快", "开心", 0.70, 0.90), ("平常", "Neutral", 0.50, 0.50),
          ("专注", "专注", 0.35, 0.62), ("低落", "悲伤", 0.20, 0.15), ("愤怒", "生气", 0.95, 0.12),
          ("痛哭", "大哭", 0.75, 0.05)]
ORDER = ["平常", "专注", "愉快", "兴奋", "愤怒", "痛哭", "低落", "平常"]
BY_NAME = {s[0]: s for s in STATES}

LIGHT = (0.34, 1.0)             # brightness (linear light) at valence 0 and at FULL_FROM
FULL_FROM = 0.75                # from this valence up the light is at full brightness and the fill is not held back
FILL = (0.14, 1.0)              # fill at arousal 0 and 1 ...
FILL_HOLD = 0.55                # ... times this at valence 0, times 1 from FULL_FROM up
SPEED = (0.10, 0.50)            # morph time per second at arousal 0 and 1
SCALE = (0.40, 1.15)            # body size at fill 0 and 1 (window radius = 1)
FLOOD_FROM, FLOOD_R, FLOOD_SOFT = 0.66, 1.75, 0.55   # past FLOOD_FROM the light also floods out to the rim

HOMES = base.HOMES / np.linalg.norm(base.HOMES, axis=1, keepdims=True)
HOME = 0.20                     # how far a mass's home is from the middle: small, so the masses overlap generously
ROAM = 0.22                     # how far a mass travels from its home, on its own path
R_MIN, R_MAX = 0.16, 0.78       # mass radius at weight 0 and 1, in body units; area ~ weight
BREATHE = 0.12                  # each mass's radius swells and shrinks by this much, at its own pace
SQUASH = 0.20                   # each mass stretches by this much along a slowly turning axis of its own
LOBE = 0.09                     # the outline's irregularity
SEEN_FROM = 0.05                # a weight below this fades out instead of staying as a speck
WARP = 0.07                     # how far the slow noise pushes the outlines
SHARP = 1.7                     # the gaussian's steepness (light): the outline
DENSITY = 2.4                   # summed light -> brightness: 1 - exp(-DENSITY * sum). Sums merge roundly
GLOW = 1.3                      # > 1: a longer, dimmer tail into the black
FOG = 2.6                       # grid cells: blur of the brightness
REACH = 0.65                    # colour presence 1 / (1 + d2 / REACH) ** TAIL: falls off far more slowly than the light,
TAIL = 1.45                     # so an overlap is a long gradient, while at its own heart a mass keeps its own hue
WEIGH = 0.15                    # how much a bigger share also wins the mix (0 = size alone speaks)
MELT = 4.5                      # grid cells at body size 1: blur of the mixed colour; scales with the body
KEEP_CHROMA = 0.6               # 0 = plain OKLab average (greys where opposite hues meet), 1 = full chroma kept. Tried 0.85 with a lower gate: it draws hard seams and a pinwheel where hues cancel

HOLD_OWN = (CHROMA.max() / CHROMA) ** 0.6     # a pale colour is drowned by a vivid one in a mix: give it more say

rng = np.random.default_rng(23)
WAVES = [(rng.uniform(0.6, 1.4), rng.uniform(0, math.tau), rng.uniform(0, math.tau), rng.uniform(0.5, 1.0))
         for _ in range(6)]
# every mass has its own path (two sines per axis, unrelated paces), its own breathing, turning and lobes
PATH_PACE = rng.uniform(0.17, 0.47, (4, 2, 2))
PATH_PHASE = rng.uniform(0, math.tau, (4, 2, 2))
BREATH_PACE = rng.uniform(0.21, 0.52, 4)
BREATH_PHASE = rng.uniform(0, math.tau, 4)
TURN_RATE = rng.uniform(0.05, 0.13, 4) * np.array([1, -1, 1, -1])
TURN_PHASE = rng.uniform(0, math.tau, 4)
SQUASH_PACE = rng.uniform(0.15, 0.40, 4)
LOBES = rng.uniform(0, math.tau, (4, 2))
LOBE_PACE = rng.uniform(0.08, 0.22, (4, 2)) * rng.choice([-1, 1], (4, 2))


def light_of(v):
    return LIGHT[0] + (LIGHT[1] - LIGHT[0]) * float(smooth(v / FULL_FROM))


def fill_of(a, v):
    return (FILL[0] + (FILL[1] - FILL[0]) * a) * (FILL_HOLD + (1 - FILL_HOLD) * float(smooth(v / FULL_FROM)))


def speed_of(a):
    return SPEED[0] + (SPEED[1] - SPEED[0]) * a


def centres_at(t, w):
    home = HOMES * (HOME * (1 - 0.6 * w))[:, None]                          # the heaviest sits nearest the middle
    path = (np.sin(PATH_PACE[:, :, 0] * t + PATH_PHASE[:, :, 0])
            + 0.6 * np.sin(PATH_PACE[:, :, 1] * 1.7 * t + PATH_PHASE[:, :, 1])) / 1.6
    c = home + ROAM * (1 - 0.5 * w)[:, None] * path                         # light masses roam more than heavy ones
    return c - 0.8 * (w[:, None] * c).sum(0)                                # the body as a whole stays in the middle


def field(t, a, v):
    """Linear-light RGB on the grid at morph time t, for arousal a and valence v."""
    w = weights(a, v)
    fill = fill_of(a, v)
    scale = SCALE[0] + (SCALE[1] - SCALE[0]) * fill
    bx, by = PX / scale, PY / scale
    wx = np.zeros_like(PX)
    wy = np.zeros_like(PX)
    for k, (freq, direction, phase, pace) in enumerate(WAVES):
        s = np.sin(freq * (bx * math.cos(direction) + by * math.sin(direction)) * math.pi + phase + t * pace * 0.6)
        if k % 2:
            wx += s
        else:
            wy += s
    wx, wy = WARP * wx / 1.7, WARP * wy / 1.7
    qx, qy = bx + wx, by + wy

    centres = centres_at(t, w)
    radius = (R_MIN + (R_MAX - R_MIN) * np.sqrt(w)) * (1 + BREATHE * np.sin(BREATH_PACE * t + BREATH_PHASE))
    amp = smooth(w / SEEN_FROM)
    total = np.zeros_like(PX)
    presence = np.empty((4, GRID, GRID), np.float32)
    for i in range(4):
        dx, dy = qx - centres[i, 0], qy - centres[i, 1]
        turn = TURN_PHASE[i] + TURN_RATE[i] * t
        squash = 1 + SQUASH * math.sin(SQUASH_PACE[i] * t + TURN_PHASE[i] * 2)
        along = (dx * math.cos(turn) + dy * math.sin(turn)) / squash
        across = (-dx * math.sin(turn) + dy * math.cos(turn)) * squash
        ang = np.arctan2(across, along)
        lobes = sum(np.sin((k + 2) * ang + LOBES[i, k] + t * LOBE_PACE[i, k]) / (k + 2) for k in range(2))
        d2 = (along ** 2 + across ** 2) / radius[i] ** 2 * (1 + LOBE * lobes) ** 2
        total += amp[i] * np.exp(-SHARP * d2)
        presence[i] = amp[i] * HOLD_OWN[i] * (w[i] / w.max()) ** WEIGH / (1.0 + d2 / REACH) ** TAIL

    norm = presence / (presence.sum(0) + 1e-9)
    melt = MELT * scale
    colour = ndimage.gaussian_filter(np.tensordot(norm, LABS, ([0], [0])), (melt, melt, 0), mode="nearest")
    # Opposite hues average toward grey. Give the mix back most of the chroma its parts had.
    want = ndimage.gaussian_filter(np.tensordot(norm, CHROMA, ([0], [0])), melt, mode="nearest")
    have = np.hypot(colour[..., 1], colour[..., 2])
    colour[..., 1:] *= (1 + KEEP_CHROMA * (want / np.maximum(have, 0.02) - 1) * smooth(have / 0.03))[..., None]

    body = 1 - np.exp(-DENSITY * total)
    flood_r = FLOOD_R * smooth((fill - FLOOD_FROM) / (1 - FLOOD_FROM))
    flood = smooth((flood_r - np.hypot(PX + wx * scale, PY + wy * scale)) / FLOOD_SOFT)
    bright = ndimage.gaussian_filter(1 - (1 - body) * (1 - flood), FOG, mode="nearest") ** GLOW
    rgb = ((colour @ M2I.T) ** 3) @ M1I.T
    return np.clip(rgb, 0, None) * (bright * light_of(v))[..., None]


# ---------------------------------------------------------------- sheets
def shares(w):
    return "  ".join(f"{n} {round(x * 100)}%" for n, x in zip(NAMES, w))


def blank(size):
    surface = base.pygame.Surface(size)
    surface.fill((0, 0, 0))
    return surface


def swatches(surface, at):
    x, y = at
    for name, colour in zip(NAMES, COLOURS):
        base.pygame.draw.circle(surface, base.pygame.Color(colour), (x + 12, y + 14), 11)
        text(surface, f"{name} {colour}", 18, (x + 30, y))
        x += 210


SHEET_T = 31.0


def sheet(path):
    cell, pad, top, foot = 520, 24, 96, 92
    out = blank((4 * cell + 5 * pad, top + 2 * (cell + foot)))
    text(out, "七个状态，黑底上的一团光（细圈是圆孔的边，实物上没有）", 26, (pad, 14))
    swatches(out, (pad, 56))
    text(out, "规则：明暗定亮度，活跃定铺开和快慢；四团颜色各自的大小就是它的占比", 17, (pad + 4 * 210 + 30, 58),
         (150, 146, 138))
    for k, (name, word, a, v) in enumerate(STATES):
        row, col = divmod(k, 4)
        x = pad + col * (cell + pad) + (row * (cell + pad) // 2)
        y = top + row * (cell + foot)
        base.window(out, frame(field(SHEET_T + 9.0 * k, a, v)), (x, y), cell)
        text(out, f"{name}（{word}）  活跃 {a:.2f}  明暗 {v:.2f}", 21, (x, y + cell + 8), (235, 230, 220))
        text(out, shares(weights(a, v)), 16, (x, y + cell + 42))
    base.pygame.image.save(out, str(path))


def motion(path, name="平常", every=8.0, count=6):
    """One state at `count` moments `every` seconds apart (demo time), so the paths can be compared."""
    _, _, a, v = BY_NAME[name]
    cell, pad, top = 400, 20, 64
    out = blank((count * cell + (count + 1) * pad, top + cell + 48))
    text(out, f"「{name}」每隔 {every:g} 秒一张（演示里时间是压缩过的）：四团各走各的路，大小和形状都在变", 24, (pad, 14))
    for k in range(count):
        x = pad + k * (cell + pad)
        base.window(out, frame(field(SHEET_T + k * every * speed_of(a), a, v)), (x, top), cell)
        text(out, f"{k * every:g} 秒", 18, (x, top + cell + 8))
    base.pygame.image.save(out, str(path))


# ---------------------------------------------------------------- video
HOLD, MOVE = 5.0, 2.9


def at_time(sec):
    """(arousal, valence, label) at `sec`."""
    step = HOLD + MOVE
    k = min(int(sec // step), len(ORDER) - 1)
    here = BY_NAME[ORDER[k]]
    into = sec - k * step
    if into <= HOLD or k == len(ORDER) - 1:
        return here[2], here[3], here[0]
    there = BY_NAME[ORDER[k + 1]]
    mix = float(smooth((into - HOLD) / MOVE))
    return here[2] + (there[2] - here[2]) * mix, here[3] + (there[3] - here[3]) * mix, f"{here[0]} → {there[0]}"


def video(path, stills=()):
    """Write the MP4; also save the frames at the seconds in `stills`, for looking at."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("blobs_look_five: ffmpeg not found on PATH, no MP4.", file=sys.stderr)
        return
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(path)],
        stdin=subprocess.PIPE)
    start = time.perf_counter()
    length = len(ORDER) * HOLD + (len(ORDER) - 1) * MOVE
    count = round(length * FPS)
    wanted = {round(s * FPS): s for s in stills}
    t = SHEET_T
    for n in range(count):
        a, v, label = at_time(n / FPS)
        t += speed_of(a) / FPS
        surface = to_surface(frame(field(t, a, v))).copy()
        text(surface, label, 22, (12, 8), (150, 146, 138))
        text(surface, "演示：时间已压缩", 16, (12, SIZE - 30), (110, 106, 100))
        proc.stdin.write(base.pygame.image.tobytes(surface, "RGB"))
        if n in wanted:
            base.pygame.image.save(surface, str(HERE / f"_r5_frame_{wanted[n]:04.1f}.png"))
    proc.stdin.close()
    proc.wait()
    print(f"video: {count} frames, {length:.1f} s, rendered in {time.perf_counter() - start:.0f} s")


def bench():
    start = time.perf_counter()
    for n in range(100):
        field(n * 0.01, 0.6, 0.6)
    return (time.perf_counter() - start) / 100 * 1000


if __name__ == "__main__":
    sheet(HERE / "blobs_seven_r5.png")
    motion(HERE / "blobs_motion_r5.png")
    print(f"field maths on a {GRID} grid, colour conversion and blurs included, no upscale: {bench():.2f} ms per frame")
    if "--no-video" not in sys.argv:
        video(HERE / "blobs_seven_r5.mp4", stills=(2.5, 6.5, 10.4, 14.0, 18.3, 22.0, 26.2, 30.0, 34.1, 38.0, 42.0, 46.5, 49.9, 58.0))
