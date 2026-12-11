"""Milliseconds per LightEngine.render() call. Run from the player directory, on the laptop or the Pi:
uv run python out/blobs/bench_engine.py      (average of 200 frames after 20 warm-up frames)"""

import copy
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import common                       # noqa: E402
from light_engine import LightEngine    # noqa: E402

STATES = {"平常": dict(energy=0.5, tone=0.5), "兴奋": dict(energy=0.95, tone=0.75)}
FRAMES, WARM, REPEATS = 200, 20, 3     # the best of 3 runs of 200 is reported, and their mean: a busy machine inflates the mean


def bench(field_res, size, state):
    cfg = copy.deepcopy(common.load_config("demo"))
    cfg["light"]["field_res"] = field_res
    engine = LightEngine(cfg, size, 0, bleed=24 / 380)
    state = dict(awake_level=1.0, phase=0.0, **state)
    layers = {"levels": [0.7, 0.7, 0.7, 0.7]}
    for _ in range(WARM):
        engine.render(1 / 30, state, layers)
    runs = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for _ in range(FRAMES):
            engine.render(1 / 30, state, layers)
        runs.append((time.perf_counter() - start) / FRAMES * 1000)
    return min(runs), sum(runs) / len(runs)


if __name__ == "__main__":
    print("ms per render(), best run (mean of runs)")
    print("field_res  size   " + "          ".join(STATES))
    for res in (128, 64):
        for size in (808, 404):
            print(f"{res:9d}  {size:4d}   " + "   ".join("{:6.2f} ({:6.2f})".format(*bench(res, size, s)) for s in STATES.values()))
