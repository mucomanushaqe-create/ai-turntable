"""Look prototype, round six: round five with the pie-like borders melted. Not the engine.

Run from the player directory:  uv run python out/blobs/blobs_look_six.py   (--no-video skips the MP4)
Writes blobs_seven_r6.png, blobs_motion_r6.png, blobs_pie_r6.png and blobs_seven_r6.mp4 next to this file.

Everything is round five's (blobs_look_five.py: structure, colours, light / fill / speed rules, paths) except how the
four colours are mixed where masses meet. Why round five drew lines there:
  1. each mass's colour presence fell off within about half its own radius, so two equal masses shared the ground
     out like a map: the mix went from one colour to the other in a narrow strip;
  2. the blur of the mix was narrower than that strip was long;
  3. the chroma given back to the mix was given back right up to the neutral point, where opposite hues cancel. There
     the hue turns fast, so full chroma on both sides of it reads as a line, and three or four of them as a pie.
Round six: presence reaches across the whole body (every colour is a little present everywhere), the mix weights are
blurred at a scale tied to the body, and where hues cancel the mix is allowed to go pale, like light, instead of
being pushed back to full colour.
"""

import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import blobs_look_five as five
from blobs_look_five import (BREATH_PACE, BREATH_PHASE, BREATHE, BY_NAME, CHROMA, DENSITY, FLOOD_FROM, FLOOD_R,
                             FLOOD_SOFT, FOG, GLOW, HOLD_OWN, LABS, LOBE, LOBE_PACE, LOBES, ORDER, R_MAX, R_MIN, SCALE,
                             SHARP, SQUASH, SQUASH_PACE, TURN_PHASE, TURN_RATE, WARP, WAVES, WEIGH, at_time, base,
                             centres_at, fill_of, light_of, speed_of)
from blobs_look_five import FPS, GRID, M1I, M2I, PX, PY, SIZE, frame, smooth, text, to_surface, weights

HERE = Path(__file__).parent

REACH = 1.0                     # colour presence 1 / (1 + d2 / REACH) ** TAIL. Round five: 0.65 and 1.45
TAIL = 1.35
EVERYWHERE = 0.02               # each colour is this much present all through the body, times its share
MELT = 9.5                     # grid cells at body size 1: blur of the mix weights. Round five: 4.5 (on the colour)
KEEP_CHROMA = 0.5              # as round five's 0.6, but ...
PALE_BELOW = (0.008, 0.04)       # ... below this much chroma in the plain mix nothing is given back: it stays pale
PALE_LIFT = 0.02                # and the pale places are this much lighter (OKLab L), like light adding up
LEAD, LEAD_MIX = 1.8, 0.65       # weights ** LEAD, renormalised, mixed in this much: the leading colour keeps its hue
SEEN_FROM = 0.09                # a weight below this fades out instead of staying as a speck. Round five: 0.05
FLOOD_LEVEL = 0.84              # the light that floods out to the rim is this bright; the masses stay at 1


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
        presence[i] = amp[i] * HOLD_OWN[i] * ((w[i] / w.max()) ** WEIGH / (1.0 + d2 / REACH) ** TAIL
                                              + EVERYWHERE * w[i] / w.max())

    norm = presence / (presence.sum(0) + 1e-9)
    melt = MELT * scale
    norm = ndimage.gaussian_filter(norm, (0, melt, melt), mode="nearest", truncate=2.5)
    # After the blur the weights are smooth everywhere. Lean them toward whichever colour leads (still smooth, so
    # still no line), so the long gradients run between colours and not through a wide grey.
    lead = norm ** LEAD
    lead /= lead.sum(0) + 1e-9
    norm = norm + LEAD_MIX * (lead - norm)
    colour = np.tensordot(norm, LABS, ([0], [0]))
    want = np.tensordot(norm, CHROMA, ([0], [0]))
    have = np.hypot(colour[..., 1], colour[..., 2])
    full = smooth((have - PALE_BELOW[0]) / (PALE_BELOW[1] - PALE_BELOW[0]))     # 0 where the hues cancel
    colour[..., 1:] *= (1 + KEEP_CHROMA * (want / np.maximum(have, 0.02) - 1) * full)[..., None]
    colour[..., 0] += PALE_LIFT * (1 - full)

    body = 1 - np.exp(-DENSITY * total)
    flood_r = FLOOD_R * smooth((fill - FLOOD_FROM) / (1 - FLOOD_FROM))
    flood = FLOOD_LEVEL * smooth((flood_r - np.hypot(PX + wx * scale, PY + wy * scale)) / FLOOD_SOFT)
    bright = ndimage.gaussian_filter(1 - (1 - body) * (1 - flood), FOG, mode="nearest") ** GLOW
    rgb = ((colour @ M2I.T) ** 3) @ M1I.T
    return np.clip(rgb, 0, None) * (bright * light_of(v))[..., None]


FIVE_FIELD = five.field
five.field = field              # round five's sheet() and motion() now draw round six


def pie(path, names=("平常", "专注"), moments=(0.0, 16.0, 40.0)):
    """Round five above round six at the same moments."""
    cell, pad, top = 400, 20, 64
    cols = len(names) * len(moments)
    out = five.blank((cols * cell + (cols + 1) * pad, top + 2 * (cell + 44)))
    text(out, "交界：上排第五轮，下排第六轮，同样的时刻", 24, (pad, 14))
    k = 0
    for name in names:
        _, _, a, v = BY_NAME[name]
        for sec in moments:
            t = five.SHEET_T + sec * speed_of(a)
            x = pad + k * (cell + pad)
            for row, (f, label) in enumerate(((FIVE_FIELD, "第五轮"), (field, "第六轮"))):
                y = top + row * (cell + 44)
                base.window(out, frame(f(t, a, v)), (x, y), cell)
                text(out, f"{name}  {sec:g} 秒  {label}", 18, (x, y + cell + 8))
            k += 1
    base.pygame.image.save(out, str(path))


def video(path, stills=()):
    """Write the MP4; also save the frames at the seconds in `stills`, for looking at."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("blobs_look_six: ffmpeg not found on PATH, no MP4.", file=sys.stderr)
        return
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(path)],
        stdin=subprocess.PIPE)
    start = time.perf_counter()
    length = len(ORDER) * five.HOLD + (len(ORDER) - 1) * five.MOVE
    count = round(length * FPS)
    wanted = {round(s * FPS): s for s in stills}
    t = five.SHEET_T
    for n in range(count):
        a, v, label = at_time(n / FPS)
        t += speed_of(a) / FPS
        surface = to_surface(frame(field(t, a, v))).copy()
        text(surface, label, 22, (12, 8), (150, 146, 138))
        text(surface, "演示：时间已压缩", 16, (12, SIZE - 30), (110, 106, 100))
        proc.stdin.write(base.pygame.image.tobytes(surface, "RGB"))
        if n in wanted:
            base.pygame.image.save(surface, str(HERE / f"_r6_frame_{wanted[n]:04.1f}.png"))
    proc.stdin.close()
    proc.wait()
    print(f"video: {count} frames, {length:.1f} s, rendered in {time.perf_counter() - start:.0f} s")


def bench():
    start = time.perf_counter()
    for n in range(100):
        field(n * 0.01, 0.6, 0.6)
    return (time.perf_counter() - start) / 100 * 1000


if __name__ == "__main__":
    pie(HERE / "blobs_pie_r6.png")
    five.sheet(HERE / "blobs_seven_r6.png")
    five.motion(HERE / "blobs_motion_r6.png")
    print(f"field maths on a {GRID} grid, colour conversion and blurs included, no upscale: {bench():.2f} ms per frame")
    if "--no-video" not in sys.argv:
        video(HERE / "blobs_seven_r6.mp4", stills=(1.0, 2.5, 4.0, 6.5, 8.5, 10.4, 12.5, 14.0, 22.0, 34.0, 42.0, 50.0,
                                                    56.5, 58.5, 60.0))
