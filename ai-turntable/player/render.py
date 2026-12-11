"""render: a timetable in, a video with sound out. Offline, simulated time only.

    uv run python render.py timetables/morning.toml [--out DIR]

simulate() is the whole simulation (no ffmpeg, no clock, no sleeping); main() adds the
WAV and the MP4. The timetable format is in the docstring of load_timetable().
"""

import argparse
import copy
import math
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import common
from light_engine import LightEngine
from music_engine import MusicEngine
from state import StateEngine

EPOCH = 1_700_000_000.0     # the simulated wall clock starts here; only demo-mode phase ignores it
EPS = 1e-9


@dataclass
class Frame:
    t: float
    rgb: np.ndarray          # (size, size, 3) uint8, straight from LightEngine
    state: dict
    caption: str


@dataclass
class Result:
    audio: np.ndarray = None                      # float32, mono, exactly duration * sample_rate
    states: list = field(default_factory=list)    # (t, state) for every state step
    blocks: list = field(default_factory=list)    # (t, awake_level, layers) for every audio block


def load_timetable(path) -> dict:
    """TOML: mode, duration, seed, then [[at]] rows. In a row, `t` is the time, `caption` is
    shown in the video only, every other key goes to StateEngine.set() at that time."""
    with open(path, "rb") as f:
        tt = tomllib.load(f)
    tt["at"] = sorted(tt.get("at", []), key=lambda row: row["t"])
    return tt


def simulate(tt: dict, cfg: dict | None = None, size: int | None = None, fps: float | None = None,
             frames: bool = True):
    """Generator: yields a Frame per video frame; its return value is a Result.
    frames=False skips the picture (audio and states only). The reactions file is redirected
    to a temporary folder, so the real data/reactions.jsonl is never touched."""
    cfg = copy.deepcopy(cfg if cfg is not None else common.load_config(tt.get("mode")))
    size = int(size or cfg["render"]["size"])
    fps = float(fps or cfg["render"]["fps"])
    seed = int(tt.get("seed", 0))
    duration = float(tt["duration"])
    sr, block = int(cfg["audio"]["sample_rate"]), int(cfg["audio"]["block"])
    period_s, period_f, period_b = 1.0 / cfg["state"]["rate_hz"], 1.0 / fps, block / sr
    n_blocks, n_frames = math.ceil(duration * sr / block), int(duration * fps + EPS)
    rows = tt.get("at", [])

    with tempfile.TemporaryDirectory() as tmp:
        cfg["state"]["reactions_file"] = str(Path(tmp) / "reactions.jsonl")
        state_engine, music = StateEngine(cfg), MusicEngine(cfg, seed)
        light = LightEngine(cfg, size, seed) if frames else None
        res, chunks = Result(), []
        i = k_state = k_frame = b = 0
        state, layers, caption = {}, music.layers(), ""
        while b < n_blocks or (frames and k_frame < n_frames):
            t_row = rows[i]["t"] if i < len(rows) else math.inf
            t_state = k_state * period_s if k_state * period_s < duration else math.inf
            t_frame = k_frame * period_f if frames and k_frame < n_frames else math.inf
            t_block = b * period_b if b < n_blocks else math.inf
            t = min(t_row, t_state, t_frame, t_block)
            if t_row <= t + EPS:                                  # a step change in an input
                row = rows[i]
                i += 1
                caption = row.get("caption", caption)
                state_engine.set(**{k: v for k, v in row.items() if k not in ("t", "caption")})
            elif t_state <= t + EPS:
                state = state_engine.step(period_s, EPOCH + t_state)
                state["seq"] = k_state + 1
                res.states.append((t_state, state))
                k_state += 1
            elif t_frame <= t + EPS:
                rgb = light.render(period_f, state, layers)
                yield Frame(t_frame, rgb, state, caption)
                k_frame += 1
            else:
                chunks.append(music.render(block, state))
                layers = music.layers()
                res.blocks.append((t_block, state.get("awake_level", 0.0), layers))
                b += 1
    res.audio = np.concatenate(chunks)[: round(duration * sr)]
    return res


def drain(gen, each=None) -> Result:
    """Run a simulate() generator to the end, calling each(frame) on every frame."""
    while True:
        try:
            frame = next(gen)
        except StopIteration as done:
            return done.value
        if each is not None:
            each(frame)


# ---- the video frame ----------------------------------------------------------------

def find_font(cfg):
    """A path to the first caption font on this machine, or None."""
    import pygame
    pygame.font.init()
    for name in cfg["render"]["caption_fonts"]:
        path = pygame.font.match_font(name)
        if path:
            return path
    return None


class Canvas:
    """Black canvas a little larger than the circle; the caption sits in a strip below it."""

    def __init__(self, cfg: dict, size: int):
        import pygame
        self.pygame = pygame
        r = cfg["render"]
        margin, strip = round(size * r["canvas_margin"]), round(size * r["caption_strip"])
        self.w = (size + 2 * margin) // 2 * 2
        self.h = (size + 2 * margin + strip) // 2 * 2
        self.x, self.y, self.size = (self.w - size) // 2, margin, size
        self.strip = (self.y + size + margin // 2, self.h)
        path = find_font(cfg)
        self.font = pygame.font.Font(path, max(round(size * r["caption_height"]), 8)) if path else None
        self.grey = (r["caption_grey"],) * 3
        self._shown = ""
        self.buf = np.zeros((self.h, self.w, 3), np.uint8)

    def compose(self, rgb: np.ndarray, caption: str) -> bytes:
        self.buf[self.y:self.y + self.size, self.x:self.x + self.size] = rgb
        if self.font is not None and caption != self._shown:
            self.buf[self.strip[0]:] = 0
            if caption:
                surf = self.font.render(caption, True, self.grey, (0, 0, 0))
                w, h = surf.get_size()
                w = min(w, self.w)
                text = np.frombuffer(self.pygame.image.tobytes(surf, "RGB"), np.uint8).reshape(h, surf.get_width(), 3)
                y0 = self.strip[0] + max((self.strip[1] - self.strip[0] - h) // 2, 0)
                x0 = (self.w - w) // 2
                self.buf[y0:y0 + h, x0:x0 + w] = text[:self.strip[1] - y0, :w]
            self._shown = caption
        return self.buf.tobytes()


# ---- files -----------------------------------------------------------------------------

def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="timetable -> WAV + MP4")
    parser.add_argument("timetable")
    parser.add_argument("--out", help="output folder (default: [render] out_dir)")
    args = parser.parse_args()

    path = Path(args.timetable)
    tt = load_timetable(path)
    cfg = common.load_config(tt.get("mode"))
    out = Path(args.out) if args.out else common.ROOT / cfg["render"]["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    name, size, fps = path.stem, cfg["render"]["size"], cfg["render"]["fps"]
    sr = cfg["audio"]["sample_rate"]

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("render: ffmpeg not found on PATH, writing the WAV only.", file=sys.stderr)
    canvas = Canvas(cfg, size) if ffmpeg else None
    if canvas and canvas.font is None:
        print("render: none of [render] caption_fonts is installed, the video has no captions.", file=sys.stderr)

    silent = out / f"{name}.video.mp4"
    proc = None
    if ffmpeg:
        proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{canvas.w}x{canvas.h}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-preset", cfg["render"]["x264_preset"], "-crf", str(cfg["render"]["x264_crf"]),
             "-tune", cfg["render"]["x264_tune"],
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)],
            stdin=subprocess.PIPE)

    start = time.perf_counter()

    def send(frame: Frame) -> None:
        if proc is not None:
            proc.stdin.write(canvas.compose(frame.rgb, frame.caption))

    try:
        res = drain(simulate(tt, cfg, size, fps, frames=proc is not None), send)
    finally:
        if proc is not None:
            proc.stdin.close()
            proc.wait()
    write_wav(out / f"{name}.wav", res.audio, sr)
    if proc is not None and proc.returncode == 0:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(out / f"{name}.wav"),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", cfg["render"]["audio_bitrate"], "-shortest",
                        str(out / f"{name}.mp4")], check=True)
        silent.unlink()
    elif proc is not None:
        print("render: ffmpeg failed, no MP4.", file=sys.stderr)
    print(f"render: {name} done in {time.perf_counter() - start:.1f} s -> {out}")


if __name__ == "__main__":
    main()
