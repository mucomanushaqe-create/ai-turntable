"""record: the cover and its sound on the device, learning from the room. The live side of site/days.py:
the same engine (cppn_engine), the same episodes (learning.Watcher) and the same learner, fed by `state`.

Takes the place of music + light: in [run] programs use ["sense", "state", "record", "arm"] (and "voice" on the Pi).
Each minute someone is there, one minute of an episode; each night, the learner's nightly step. Everything the
object has learned is kept in [record] memory_file, so it remembers its room across restarts. Each minute's
numbers go to [record] album_dir, one file a day: the path an album would replay.
"""

import datetime
import json
import os
import sys
import threading
import time

import numpy as np
import pygame

try:
    import sounddevice as sd
except (ImportError, OSError):     # no sound card library: the cover still runs, silently
    sd = None

import common
import cppn_engine as c
import learning as L


def numbers(state: dict) -> np.ndarray:
    """The state program's room reading as the three numbers, each -1..1."""
    return np.array([2 * state.get(k, .5) - 1 for k in ("tone", "energy", "dominance")], float)


class Sound:
    """Plays clips from the engine back to back, each fading into the next. A thread renders the next clip
    from the latest numbers while the current one plays, so the music follows the room within one clip."""

    def __init__(self, r: dict, music: dict, obj: dict, lock: threading.Lock):
        self.sr, self.clip, self.music, self.obj, self.lock = int(r["sample_rate"]), float(r["clip_seconds"]), music, obj, lock
        self.e, self.heart, self.volume = np.zeros(3), None, 1.0
        self.voices, self.ready, self.stream = [], None, None    # voices: [clip, position]
        self.xfade = int(self.sr * 1.0)                         # sound() fades its first and last second
        threading.Thread(target=self._render, daemon=True).start()
        if sd is not None and r["sound"]:
            try:
                self.stream = sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32", callback=self._play,
                                              device=r["device"] or None)
                self.stream.start()
            except Exception as e:
                print(f"record: no sound card ({e}), cover only", flush=True)

    def _render(self):
        while True:
            if self.ready is None:
                with self.lock:
                    x, _ = c.sound(self.e, self.obj, self.music, seconds=self.clip, sr=self.sr, heart_bpm=self.heart)
                self.ready = x
            time.sleep(.05)

    def _play(self, out, frames, time_info, status):
        if self.ready is not None and (not self.voices or len(self.voices[-1][0]) - self.voices[-1][1] <= self.xfade):
            self.voices.append([self.ready, 0]); self.ready = None
        buf = np.zeros(frames, np.float32)
        for v in self.voices:
            part = v[0][v[1]:v[1] + frames]; buf[:len(part)] += part; v[1] += frames
        self.voices = [v for v in self.voices if v[1] < len(v[0])]
        out[:, 0] = buf * self.volume

    def close(self):
        if self.stream is not None:
            self.stream.abort(); self.stream.close()


def main() -> None:
    cfg = common.load_config(common.parse_mode("record: the cover and its sound, learning from the room"))
    r, s = cfg["record"], cfg["screen"]
    try:
        bus = common.Bus(cfg, "record")
    except OSError:
        sys.exit(f"record: port {cfg['net']['record']} is taken, is it already running?")
    memory, albums = (str(common.ROOT / p) for p in (r["memory_file"], r["album_dir"]))
    if os.path.exists(memory):
        learner = L.Learner.load(memory); print(f"record: remembering its room from {memory}", flush=True)
    else:
        learner = L.Learner(c.make_object(int(r["seed"])), seed=int(r["seed"])); print("record: a new object", flush=True)
    obj, watch, lock = learner.o, L.Watcher(learner, int(r["episode_minutes"])), threading.Lock()
    sound = Sound(r, cfg["styles"][cfg["state"]["style"]]["music"], obj, lock)

    pygame.display.init()
    flags = pygame.FULLSCREEN if s["fullscreen"] else 0
    screen = pygame.display.set_mode((s["width"], s["height"]), flags)
    pygame.display.set_caption("record")
    radius = s["circle_r"] + max(s["circle_bleed"], 0)
    at = (s["circle_x"] - radius, s["circle_y"] - radius)
    os.makedirs(albums, exist_ok=True); os.makedirs(os.path.dirname(memory) or ".", exist_ok=True)

    state, e_drawn, drawn_at = {"awake_level": 0.0}, None, 0.0
    minute_len, next_minute, open_minute, was_present = float(r["minute_seconds"]), time.monotonic(), False, False
    today = datetime.date.today()
    print(f"record: running ({cfg['mode']}), cover {r['cover_px']} px, minute = {minute_len:g} s", flush=True)
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    raise KeyboardInterrupt
            for msg in bus.recv():
                if msg["type"] == "state":
                    state = msg
            e = numbers(state)
            body = state.get("body") or {}
            sound.e, sound.heart = e, body.get("heart_bpm")
            sound.volume = float(state.get("volume", 1.0)) * float(state.get("awake_level", 1.0))

            now = time.monotonic()
            if now >= next_minute:                       # one minute of the room: the same steps as the simulation
                next_minute += minute_len
                present = float(state.get("presence", 0)) >= .5
                goal = 2 * (cfg["state"]["goal_morning"] + (cfg["state"]["goal_night"] - cfg["state"]["goal_morning"])
                            * float(state.get("phase", 0))) - 1
                with lock:
                    if open_minute:                      # close the last minute with what the room did since
                        watch.end(e, goal, left=was_present and not present)
                    if present:
                        shown = watch.begin(e, datetime.datetime.now().hour)
                        with open(os.path.join(albums, f"{today}.jsonl"), "a") as f:
                            f.write(json.dumps({"t": time.time(), "P": round(shown[0], 3), "A": round(shown[1], 3),
                                                "D": round(shown[2], 3)}) + "\n")
                    else:
                        watch.absent()
                    open_minute, was_present = present, present
                    if datetime.date.today() != today:   # the nightly step, then remember
                        info = learner.end_of_day(); today = datetime.date.today()
                        print(f"record: night: score {info['score']:+.2f}, {info['connections']} connections", flush=True)
                    learner.save(memory)

            if e_drawn is None or np.abs(e - e_drawn).max() > r["redraw_change"] or now - drawn_at > r["redraw_seconds"]:
                with lock:
                    img = c.picture(e, obj, int(r["cover_px"]))
                surf = pygame.transform.smoothscale(pygame.surfarray.make_surface(img.swapaxes(0, 1)), (2 * radius, 2 * radius))
                surf.set_alpha(round(255 * float(state.get("awake_level", 1.0))))
                screen.fill((0, 0, 0)); screen.blit(surf, at); pygame.display.flip()
                e_drawn, drawn_at = e, now
            bus.alive(P=round(e[0], 2), A=round(e[1], 2), D=round(e[2], 2), temp=round(obj["temp"], 3))
            time.sleep(cfg["net"]["poll_seconds"])
    except KeyboardInterrupt:
        pass
    finally:
        with lock:
            learner.save(memory)
        sound.close(); bus.close(); pygame.quit()


if __name__ == "__main__":
    main()
