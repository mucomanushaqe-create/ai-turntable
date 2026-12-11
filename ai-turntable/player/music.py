"""music: plays MusicEngine through the sound card and tells the light what each layer is doing.

If the sound card cannot be opened or dies, the engine keeps rendering on a timer (silently)
so `layers` keep flowing, and the card is retried every [audio] retry_seconds.
"""

import collections
import sys
import threading
import time

import numpy as np

try:
    import sounddevice as sd
    IMPORT_ERROR = ""
except (ImportError, OSError) as e:      # e.g. Linux without libportaudio2: run silent
    sd = None
    IMPORT_ERROR = f"sounddevice is unavailable ({e})"

import common
from music_engine import MusicEngine

TARGETS = ["light", "debug"]


class Player:
    """One engine, rendered either by the sound card's callback or, with no card, by the main loop."""

    def __init__(self, cfg: dict):
        a = cfg["audio"]
        self.sr = int(a["sample_rate"])
        self.block = int(a["block"])
        self.channels = int(a["channels"])
        self.device = a["device"] or None
        self.engine = MusicEngine(cfg)
        self.state = {"awake_level": 0.0}      # silent until the first `state` arrives
        self.pending = collections.deque(maxlen=256)   # layers dicts not yet sent
        self.lock = threading.Lock()           # one renderer at a time
        self.blocks = 0
        self.underruns = 0
        self.stream = None
        self.error = IMPORT_ERROR
        self.failures = common.Failures("music")

    def render(self, n: int) -> np.ndarray:
        """Render one block with the latest state and stash its layers."""
        with self.lock:
            try:
                mono = self.engine.render(n, self.state)
                self.pending.append(self.engine.layers())
            except Exception:
                self.failures.note()             # counted, logged by the main loop
                mono = np.zeros(n, np.float32)   # never take the audio thread down
            self.blocks += 1
        return mono

    def _callback(self, outdata, frames, time_info, status):
        if status.output_underflow:
            self.underruns += 1
        outdata[:] = self.render(frames)[:, None]

    def open(self, fresh: bool) -> bool:
        """Try the card. fresh=False: PortAudio lists devices once at start-up, so a card
        plugged in later is only seen after a re-initialisation (nothing is open here)."""
        if sd is None:
            return False
        try:
            if not fresh:
                sd._terminate()
                sd._initialize()
            self.stream = sd.OutputStream(
                samplerate=self.sr, blocksize=self.block, device=self.device,
                channels=self.channels, dtype="float32", callback=self._callback)
            self.stream.start()
            return True
        except Exception as e:
            self.stream = None
            self.error = str(e)
            return False

    def healthy(self) -> bool:
        try:
            return self.stream is not None and self.stream.active
        except Exception:
            return False

    def close(self) -> None:
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:
                pass


def main() -> None:
    cfg = common.load_config(common.parse_mode("music: engine -> sound card, and layers for the light"))
    try:
        bus = common.Bus(cfg, "music")
    except OSError:
        print(f"music: port {cfg['net']['music']} is taken, is it already running?", flush=True)
        sys.exit(1)
    retry = float(cfg["audio"]["retry_seconds"])
    player = Player(cfg)
    period = player.block / player.sr
    stall = float(cfg["audio"]["stall_seconds"])
    poll = cfg["net"]["poll_seconds"]
    tried = False
    seen_blocks, seen_at = 0, time.monotonic()
    next_try = 0.0
    next_block = time.monotonic()
    mode = None
    print(f"music: running ({cfg['mode']}), {player.sr} Hz, block {player.block}", flush=True)
    try:
        while True:
            for msg in bus.recv():
                if msg["type"] == "state":
                    player.state = {k: v for k, v in msg.items() if k not in ("type", "t")}

            now = time.monotonic()
            if player.healthy() and player.blocks == seen_blocks and now - seen_at > stall:
                player.close()             # looks alive but nobody asks for audio any more
                print(f"music: the sound card stopped asking for audio for {stall:g} s, "
                      f"playing silently", flush=True)
            if player.blocks != seen_blocks:
                seen_blocks, seen_at = player.blocks, now
            if player.healthy():
                audio = "device"
            else:
                if player.stream is not None:      # it was running and died
                    player.close()
                    print("music: the sound card stopped, playing silently", flush=True)
                if now >= next_try:
                    next_try = now + retry
                    ok, tried = player.open(fresh=not tried), True
                    seen_at = now
                    if ok:
                        next_block = now
                        audio = "device"
                    else:
                        audio = "silent"
                        if mode != "silent":
                            print(f"music: cannot open the sound card ({player.error}), "
                                  f"silent, retrying every {retry:g} s", flush=True)
                else:
                    audio = "silent"
            if audio != mode:
                if audio == "device":
                    print("music: sound card open", flush=True)
                mode = audio
                next_block = now

            if audio == "silent":          # keep real-time pace without a card
                done = 0
                while now >= next_block and done < 8:
                    player.render(player.block)
                    next_block += period
                    done += 1
                if now >= next_block:      # far behind: do not burst
                    next_block = now + period

            while player.pending:
                try:
                    layers = player.pending.popleft()
                except IndexError:
                    break
                bus.send(TARGETS, {"type": "layers", **layers})

            player.failures.report()
            bus.alive(audio=audio, blocks=player.blocks, underruns=player.underruns,
                      errors=player.failures.count)
            time.sleep(poll)
    except KeyboardInterrupt:
        pass
    finally:
        player.close()
        bus.close()


if __name__ == "__main__":
    main()
