"""The seven demo buttons through the real chain: StateEngine (pin) -> MusicEngine -> LightEngine, demo mode.
Run from the player directory:  uv run python out/blobs/chain_seven.py   Writes chain_seven.png next to this file."""
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np
import pygame

sys.path.insert(0, ".")
import common
from light_engine import LightEngine
from music_engine import MusicEngine
from state import StateEngine

STATES = [("兴奋", .95, .75), ("愉快", .70, .90), ("平常", .50, .50), ("专注", .35, .62),
          ("低落", .20, .15), ("愤怒", .95, .12), ("痛哭", .75, .05)]
cfg = common.load_config("demo")
cfg["state"]["reactions_file"] = "out/blobs/_chain_reactions.jsonl"
size, sr, fps = 400, cfg["audio"]["sample_rate"], 30
state, music, light = StateEngine(cfg), MusicEngine(cfg, 1), LightEngine(cfg, size, 0, bleed=24 / 380)
pygame.init()
sheet = pygame.Surface((len(STATES) * size, 2 * size))
for k, (name, a, v) in enumerate(STATES):
    state.set(awake=1, phase=0.3, pin={"energy": a, "tone": v})
    for n in range(15 * fps):                       # 15 s per button; stills at 5 s and 15 s after the press
        s = state.step(1 / fps, 1e9 + n / fps)
        music.render(sr // fps, s)
        frame = light.render(1 / fps, s, music.layers())
        if n + 1 in (5 * fps, 15 * fps):
            row = 0 if n + 1 == 5 * fps else 1
            sheet.blit(pygame.image.frombuffer(frame.tobytes(), (size, size), "RGB"), (k * size, row * size))
    print(name, "energy %.2f tone %.2f" % (s["energy"], s["tone"]), "light a %.3f v %.3f" % (light.energy, light.tone),
          "mean", round(float(frame.mean()), 1), "levels", [round(x, 2) for x in music.layers()["levels"]])
state.set(pin=None)
s = state.step(1 / fps, 1e9)
print("released: energy %.2f tone %.2f" % (s["energy"], s["tone"]))
pygame.image.save(sheet, str(Path(__file__).parent / "chain_seven.png"))
