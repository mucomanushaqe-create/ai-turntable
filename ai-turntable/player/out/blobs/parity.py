"""Parity of LightEngine's field with the prototype blobs_look_six.field. Run from the player dir:
uv run python out/blobs/parity.py   (writes engine_seven.png and engine_seven_64.png too)"""

import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

import blobs_look_five as five      # noqa: E402
import blobs_look_six as six        # noqa: E402
import common                       # noqa: E402
from light_engine import LightEngine    # noqa: E402

STATES = five.STATES
BLEED = 24 / 380
MOMENTS = (0.0, 7.3, 31.0)          # morph time, added to SHEET_T


def cfg_with(field_res):
    cfg = copy.deepcopy(common.load_config("demo"))
    cfg["light"]["field_res"] = field_res
    return cfg


def parity():
    engine = LightEngine(cfg_with(six.GRID), 808, 0, bleed=BLEED)
    worst = 0.0
    for name, _, a, v in STATES:
        diffs = []
        for m in MOMENTS:
            t = five.SHEET_T + m
            mine, _ = engine._field(t, a, v, np.ones(4), 1.0)
            mine = mine.transpose(1, 2, 0)
            diffs.append(float(np.abs(mine - six.field(t, a, v)).max()))
        worst = max(worst, max(diffs))
        print(f"{name}  a={a:.2f} v={v:.2f}  max |diff| at t+{MOMENTS}: " + "  ".join(f"{d:.2e}" for d in diffs))
    print(f"worst: {worst:.2e}")
    return worst


def sheet(path, field_res):
    """The seven states through LightEngine.render, laid out like blobs_seven_r6.png."""
    cell, pad, top, foot = 520, 24, 96, 92
    out = five.blank((4 * cell + 5 * pad, top + 2 * (cell + foot)))
    five.text(out, f"LightEngine.render，field_res {field_res}，七个状态（细圈是圆孔的边，实物上没有）", 26, (pad, 14))
    five.swatches(out, (pad, 56))
    for k, (name, word, a, v) in enumerate(STATES):
        row, col = divmod(k, 4)
        x = pad + col * (cell + pad) + (row * (cell + pad) // 2)
        y = top + row * (cell + foot)
        engine = LightEngine(cfg_with(field_res), cell, 0, bleed=BLEED)
        engine.time = five.SHEET_T + 9.0 * k
        # One frame at the sheet's moment: dt 0 keeps the clock where it was set.
        state = dict(awake_level=1.0, energy=a, tone=v, phase=0.0)
        frame = engine.render(0.0, state, {"levels": [1, 1, 1, 1]})
        five.base.window(out, frame, (x, y), cell)
        five.text(out, f"{name}（{word}）  活跃 {a:.2f}  明暗 {v:.2f}", 21, (x, y + cell + 8), (235, 230, 220))
        five.text(out, five.shares(five.weights(a, v)), 16, (x, y + cell + 42))
    five.base.pygame.image.save(out, str(path))


if __name__ == "__main__":
    parity()
    sheet(HERE / "engine_seven.png", 128)
    sheet(HERE / "engine_seven_64.png", 64)
