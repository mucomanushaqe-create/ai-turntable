"""Seconds the voice model and openSMILE need for one segment. Run from the player directory, on the laptop or the Pi:
.venv/bin/python out/voice_bench.py       (no microphone needed: the input is a made-up voiced tone with noise)"""

import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common                       # noqa: E402
import voice_engine                 # noqa: E402

cfg = common.load_config("demo")["voice"]
RATE = cfg["sample_rate"]
LENGTHS = (cfg["min_seconds"], 4.0, cfg["max_seconds"])
REPEATS = 3


def signal(seconds: float) -> np.ndarray:
    """A 140 Hz voice-like tone with harmonics and vibrato, in bursts, plus noise."""
    t = np.arange(int(seconds * RATE)) / RATE
    f0 = 140 * (1 + 0.05 * np.sin(2 * np.pi * 5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    tone = sum(np.sin(k * phase) / k for k in range(1, 12))
    bursts = (np.sin(2 * np.pi * 1.5 * t) > -0.3).astype(float)
    rng = np.random.default_rng(0)
    return (0.1 * tone * bursts + 0.005 * rng.standard_normal(t.size)).astype(np.float32)


def best(fn, x) -> tuple[float, float]:
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - start)
    return min(times), sum(times) / len(times)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def report(name, fn):
    for seconds in LENGTHS:
        lo, mean = best(fn, signal(seconds))
        print(f"  {name} {seconds:4.1f} s of audio: {lo:6.2f} s best, {mean:6.2f} s mean  ({lo / seconds:5.2f} x real time)", flush=True)


print(f"threads {cfg['model_threads']}, start RSS {rss_mb():.0f} MB", flush=True)

start = time.perf_counter()
import opensmile                    # noqa: E402
smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
print(f"openSMILE import and set-up: {time.perf_counter() - start:.2f} s, RSS {rss_mb():.0f} MB", flush=True)
report("openSMILE", lambda x: smile.process_signal(x, RATE))

start = time.perf_counter()
model = voice_engine._load_onnx(Path(cfg["model"]), cfg["model_threads"])
print(f"model load: {time.perf_counter() - start:.2f} s, RSS {rss_mb():.0f} MB", flush=True)
report("model    ", model)
print(f"peak RSS {rss_mb():.0f} MB", flush=True)
