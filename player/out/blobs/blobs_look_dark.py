"""Look prototype, round two: four emotion-component blobs as light on a black ground. Not the engine.

Run from the player directory:  uv run python out/blobs/blobs_look_dark.py   (--no-video skips the MP4)
Writes blobs_states_dark.png, blobs_fill_dark.png, blobs_appear_dark.png, blobs_demo_dark.mp4 next to this file.

The four blobs are the four corners of the arousal (a) x valence (v) plane:
  明快 a*v, 安宁 (1-a)*v, 低沉 (1-a)*(1-v), 紧绷 a*(1-v).  Area follows the weight.
`fill` 0..1 is how much of the window the body of light takes: small in the middle, up to the whole circle.
"""

import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

HERE = Path(__file__).parent
SIZE = 808                      # 760 hole + 24 bleed each side
GRID = 128
FPS = 30

NAMES = ["明快", "安宁", "低沉", "紧绷"]
COLOURS = ["#FFA928", "#9FE3D2", "#8F97D6", "#EF5B7A"]
HOMES = np.array([[0.72, -0.70], [0.70, 0.72], [-0.72, 0.70], [-0.70, -0.72]])   # valence right, arousal up
STATES = [("开心", 0.85, 0.90), ("平静", 0.20, 0.70), ("低落", 0.20, 0.10), ("烦躁", 0.85, 0.15)]

R_MIN, R_MAX = 0.05, 0.86       # blob radius at weight 0 and 1, in body units; area ~ weight
SEEN_FROM = 0.05                # a weight below this fades out instead of staying as a speck
APART, TOGETHER = 0.46, 0.30    # how far from the middle the blobs sit before and after they gather
WARP = 0.10                     # how far the slow noise pushes the outlines
SHARP = 1.25                    # the gaussian's steepness (light)
MELT_POWER = 1.6                # colour mixing kernel's tail: smaller = colours melt further into each other
EDGE = (0.02, 0.92)             # where a blob's light starts, and where it is at full brightness
GLOW = 1.7                      # > 1: a longer, dimmer tail into the black
SCALE = (0.34, 1.20)            # body size at fill 0 and 1 (window radius = 1)
FLOOD_FROM = 0.55               # past this fill the light also floods outward to the rim
FLOOD_R, FLOOD_SOFT = 1.60, 0.40


# ---------------------------------------------------------------- colour
def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
               [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])
M1I, M2I = np.linalg.inv(M1), np.linalg.inv(M2)


def oklab(hex_colour):
    rgb = np.array([int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return M2 @ np.cbrt(M1 @ srgb_to_linear(rgb))


LABS = np.stack([oklab(c) for c in COLOURS])


# ---------------------------------------------------------------- field
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def weights(a, v):
    return np.array([a * v, (1 - a) * v, (1 - a) * (1 - v), a * (1 - v)])


axis = np.linspace(-1, 1, GRID, dtype=np.float32)
PX, PY = np.meshgrid(axis, axis)
rng = np.random.default_rng(7)
WAVES = [(rng.uniform(0.9, 2.0), rng.uniform(0, math.tau), rng.uniform(0, math.tau), rng.uniform(0.5, 1.0))
         for _ in range(6)]
LOBES = rng.uniform(0, math.tau, (4, 3))
LOBE_PACE = rng.uniform(0.4, 1.0, (4, 3))
DRIFT = rng.uniform(0, math.tau, (4, 2))
STRETCH = rng.uniform(0, math.tau, 4)


def field(t, w, fades, gather, fill):
    """Linear-light RGB on the grid. w: four weights; fades: four 0..1; gather: 0 apart, 1 together; fill 0..1."""
    scale = SCALE[0] + (SCALE[1] - SCALE[0]) * fill
    bx, by = PX / scale, PY / scale                           # body coordinates: the whole body grows with fill
    wx = np.zeros_like(PX)
    wy = np.zeros_like(PX)
    for k, (freq, direction, phase, pace) in enumerate(WAVES):
        s = np.sin(freq * (bx * math.cos(direction) + by * math.sin(direction)) * math.pi + phase + t * pace)
        if k % 2:
            wx += s
        else:
            wy += s
    wx, wy = WARP * wx / 1.5, WARP * wy / 1.5
    qx, qy = bx + wx, by + wy

    centres = HOMES * (APART + (TOGETHER - APART) * gather)
    centres = centres - gather * 0.85 * (w[:, None] * centres).sum(0)      # the biggest blob comes to the middle
    centres = centres + 0.06 * np.stack([np.sin(DRIFT[:, 0] + t * 0.31), np.cos(DRIFT[:, 1] + t * 0.23)], 1)

    amp = fades * smooth(w / SEEN_FROM)
    radius = R_MIN + (R_MAX - R_MIN) * np.sqrt(w)
    light = np.empty((4, GRID, GRID), np.float32)
    share = np.empty((4, GRID, GRID), np.float32)
    for i in range(4):
        dx, dy = qx - centres[i, 0], qy - centres[i, 1]
        ang = np.arctan2(dy, dx)
        turn = STRETCH[i] + t * 0.05
        along = dx * math.cos(turn) + dy * math.sin(turn)
        across = -dx * math.sin(turn) + dy * math.cos(turn)
        d2 = (along / 1.2) ** 2 + (across / 0.88) ** 2
        # the outline's lobes get gentler on small blobs, so a small share stays a soft dot, not a shard
        lobes = sum(np.sin((k + 2) * ang + LOBES[i, k] + t * 0.2 * LOBE_PACE[i, k]) / (k + 1.5) for k in range(3))
        d2 = d2 / radius[i] ** 2 * (1 + 0.10 * min(radius[i] / 0.4, 1.0) * lobes) ** 2
        light[i] = amp[i] * np.exp(-SHARP * d2)
        share[i] = amp[i] * (w[i] / w.max()) ** 0.3 / (1.0 + d2) ** MELT_POWER          # long tail: never zero, so colours melt and reach the rim

    colour = np.tensordot(share, LABS, ([0], [0])) / (share.sum(0)[..., None] + 1e-9)
    body = smooth((1 - np.prod(1 - light, 0) - EDGE[0]) / (EDGE[1] - EDGE[0]))
    flood_r = FLOOD_R * smooth((fill - FLOOD_FROM) / (1 - FLOOD_FROM))
    flood = smooth((flood_r - np.hypot(PX + wx * scale, PY + wy * scale)) / FLOOD_SOFT) * fades.max()
    bright = (1 - (1 - body) * (1 - flood)) ** GLOW
    rgb = ((colour @ M2I.T) ** 3) @ M1I.T
    return np.clip(rgb, 0, None) * bright[..., None]


yy, xx = np.mgrid[0:SIZE, 0:SIZE]
dist = np.hypot(xx - SIZE / 2 + 0.5, yy - SIZE / 2 + 0.5)
MASK = np.clip(SIZE / 2 - dist, 0, 1)[..., None].astype(np.float32)
DITHER = (np.random.default_rng(1).uniform(-0.5, 0.5, (SIZE, SIZE, 3)) / 255).astype(np.float32)


def frame(linear):
    """Grid picture in linear light -> SIZE x SIZE uint8 sRGB. Colour is converted on the grid, upscaled once."""
    small = linear_to_srgb(linear).astype(np.float32)
    big = ndimage.zoom(small, (SIZE / GRID, SIZE / GRID, 1), order=1, grid_mode=True, mode="nearest")
    return np.clip((big + DITHER) * MASK * 255 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- sheets
pygame.font.init()
FONT_FILE = next((p for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf") if Path(p).exists()), None)
RIM = (46, 46, 46)


def font(px):
    return pygame.font.Font(FONT_FILE, px)


def text(surface, s, px, at, colour=(205, 200, 190)):
    surface.blit(font(px).render(s, True, colour), at)


def to_surface(img):
    return pygame.image.frombuffer(img.tobytes(), img.shape[1::-1], "RGB")


def window(sheet, img, at, cell):
    """One round window on the sheet, with a faint ring so the hole's rim can be seen against the black."""
    sheet.blit(pygame.transform.smoothscale(to_surface(img), (cell, cell)), at)
    pygame.draw.circle(sheet, RIM, (at[0] + cell // 2, at[1] + cell // 2), cell // 2, 1)


def shares(w):
    return "   ".join(f"{n} {round(x * 100)}%" for n, x in zip(NAMES, w))


def swatches(surface, at):
    x, y = at
    for name, colour in zip(NAMES, COLOURS):
        pygame.draw.circle(surface, pygame.Color(colour), (x + 12, y + 14), 11)
        text(surface, f"{name} {colour}", 18, (x + 30, y))
        x += 210


def states_sheet(path):
    cell, pad, top = 560, 24, 96
    sheet = pygame.Surface((4 * cell + 5 * pad, top + cell + 96))
    sheet.fill((0, 0, 0))
    text(sheet, "四个情境，黑底上的一团光（铺开程度 0.5；细圈是圆孔的边，实物上没有）", 26, (pad, 14))
    swatches(sheet, (pad, 56))
    for k, (name, a, v) in enumerate(STATES):
        w = weights(a, v)
        x = pad + k * (cell + pad)
        window(sheet, frame(field(20.0 + 11.0 * k, w, np.ones(4), 1.0, 0.5)), (x, top), cell)
        text(sheet, f"{name}   活跃 {a:.2f}  明暗 {v:.2f}", 22, (x, top + cell + 10), (235, 230, 220))
        text(sheet, shares(w), 17, (x, top + cell + 46))
    pygame.image.save(sheet, str(path))


def fill_sheet(path):
    cell, pad, top = 560, 24, 60
    fills = [0.15, 0.4, 0.7, 1.0]
    sheet = pygame.Surface((4 * cell + 5 * pad, top + cell + 56))
    sheet.fill((0, 0, 0))
    text(sheet, "「开心」从一小团铺到整个圆（细圈是圆孔的边，实物上没有）", 26, (pad, 14))
    w = weights(*STATES[0][1:])
    for k, fill in enumerate(fills):
        x = pad + k * (cell + pad)
        window(sheet, frame(field(20.0, w, np.ones(4), 1.0, fill)), (x, top), cell)
        text(sheet, f"铺开 {fill:.2f}" + ("   铺满就是整个圆" if fill >= 1 else ""), 20, (x, top + cell + 12), (235, 230, 220))
    pygame.image.save(sheet, str(path))


# ---------------------------------------------------------------- timeline
ENTER_AT = [0.8, 3.2, 5.4, 7.4]          # seconds: the blobs enter in order of weight
ENTER_FADE = 3.0
GATHER = (6.0, 12.0)
STEPS = [(13.5, 17.5), (20.0, 24.0), (26.5, 30.5)]   # 开心 -> 平静 -> 低落 -> 烦躁
FILL_BASE = 0.5
FILL_UP, FILL_DOWN = (32.0, 36.0), (38.0, 42.0)
LENGTH = 43.0
MORPH = 0.35                              # morph time per second of video


def at_time(sec):
    """(morph time, weights, fades, gather, fill, label) at `sec` of the demo."""
    w = weights(*STATES[0][1:])
    label = STATES[0][0]
    for k, (start, end) in enumerate(STEPS):
        if sec >= start:
            mix = smooth((sec - start) / (end - start))
            w = weights(*STATES[k][1:]) * (1 - mix) + weights(*STATES[k + 1][1:]) * mix
            label = STATES[k + 1][0] if mix >= 1 else f"{STATES[k][0]} → {STATES[k + 1][0]}"
    order = np.argsort(-weights(*STATES[0][1:]))
    fades = np.empty(4)
    for rank, i in enumerate(order):
        fades[i] = smooth((sec - ENTER_AT[rank]) / ENTER_FADE)
    gather = smooth((sec - GATHER[0]) / (GATHER[1] - GATHER[0]))
    up = smooth((sec - FILL_UP[0]) / (FILL_UP[1] - FILL_UP[0]))
    down = smooth((sec - FILL_DOWN[0]) / (FILL_DOWN[1] - FILL_DOWN[0]))
    fill = FILL_BASE + (1 - FILL_BASE) * (up - down)
    if sec >= FILL_UP[0]:
        label += "   铺满整个圆" if up >= 1 and down <= 0 else "   铺开" if down <= 0 else "   收回"
    return 20.0 + sec * MORPH, w, fades, gather, fill, label


def appear_sheet(path):
    cell, pad, top = 440, 20, 60
    moments = [0.0, 2.6, 5.0, 8.2, 13.0]
    captions = ["黑的，什么都没有", "最大的一块先亮起来", "第二块淡入", "其余陆续出现", "漂到一起，交融"]
    sheet = pygame.Surface((len(moments) * cell + (len(moments) + 1) * pad, top + cell + 56))
    sheet.fill((0, 0, 0))
    text(sheet, "「开心」是怎么出现的（演示里时间是压缩过的；细圈是圆孔的边）", 26, (pad, 14))
    for k, sec in enumerate(moments):
        t, w, fades, gather, fill, _ = at_time(sec)
        x = pad + k * (cell + pad)
        window(sheet, frame(field(t, w, fades, gather, fill)), (x, top), cell)
        text(sheet, f"{sec:.0f} 秒   {captions[k]}", 20, (x, top + cell + 12), (235, 230, 220))
    pygame.image.save(sheet, str(path))


def demo(path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("blobs_look_dark: ffmpeg not found on PATH, no MP4.", file=sys.stderr)
        return
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(path)],
        stdin=subprocess.PIPE)
    start = time.perf_counter()
    count = round(LENGTH * FPS)
    for n in range(count):
        t, w, fades, gather, fill, label = at_time(n / FPS)
        surface = to_surface(frame(field(t, w, fades, gather, fill))).copy()
        text(surface, label, 22, (12, 8), (150, 146, 138))
        text(surface, "演示：时间已压缩", 16, (12, SIZE - 30), (110, 106, 100))
        proc.stdin.write(pygame.image.tobytes(surface, "RGB"))
    proc.stdin.close()
    proc.wait()
    print(f"video: {count} frames in {time.perf_counter() - start:.0f} s")


def bench():
    w = weights(0.6, 0.6)
    start = time.perf_counter()
    for n in range(200):
        field(n * 0.01, w, np.ones(4), 1.0, 0.5)
    return (time.perf_counter() - start) / 200 * 1000


if __name__ == "__main__":
    states_sheet(HERE / "blobs_states_dark.png")
    fill_sheet(HERE / "blobs_fill_dark.png")
    appear_sheet(HERE / "blobs_appear_dark.png")
    print(f"field maths on a {GRID} grid, colour conversion included, no upscale: {bench():.2f} ms per frame")
    if "--no-video" not in sys.argv:
        demo(HERE / "blobs_demo_dark.mp4")
