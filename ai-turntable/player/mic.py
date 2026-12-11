"""mic: microphone -> one number, 0...1, "how much louder than the room's noise floor".

Only loudness is kept: the audio callback reduces each block to a mean square and drops the samples.
Library use: Mic(cfg["mic"]).poll(). Bench use: `uv run python mic.py --list` and `--device XVF3800 --channels 6`.
"""

import argparse
import collections
import math
import sys
import threading
import time

import numpy as np

try:
    import sounddevice as sd
    IMPORT_ERROR = ""
except (ImportError, OSError) as e:      # e.g. Linux without libportaudio2: no microphone, nothing else
    sd = None
    IMPORT_ERROR = f"sounddevice is unavailable ({e})"


def _alpha(dt: float, tau: float) -> float:
    """One-pole step size for dt seconds and time constant tau."""
    return 1.0 if tau <= 0 else 1.0 - math.exp(-dt / tau)


class Level:
    """Block loudness -> 0...1 above the noise floor. Pure: no sound card, no clock, deterministic."""

    def __init__(self, cfg: dict):
        self.min_db = cfg["min_db"]
        self._attack = cfg["attack_tau"]
        self._release = cfg["release_tau"]
        self._fall = cfg["floor_fall_tau"]
        self._rise = cfg["floor_rise_tau"]
        self._margin = cfg["margin_db"]
        self._span = cfg["span_db"]
        self.floor_db = max(cfg["floor_start_db"], self.min_db)
        self.db = self.floor_db          # start level with the floor: no jump at start-up
        self.value = 0.0

    def feed(self, mean_square: float, dt: float) -> float:
        """One block: its mean square (full scale = 1.0) and its length in seconds. Returns the value."""
        if isinstance(dt, bool) or not (isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0):
            return self.value
        try:
            if isinstance(mean_square, bool) or not (math.isfinite(mean_square) and mean_square > 0):
                return self.value                       # a dropout or garbage says nothing about the room: skip it
            block = min(0.0, max(self.min_db, 10.0 * math.log10(mean_square)))
        except (TypeError, ValueError, OverflowError):
            return self.value
        self.db += (block - self.db) * _alpha(dt, self._attack if block > self.db else self._release)
        # the floor follows the raw blocks: pauses between words pull it down, a steady sound is absorbed slowly
        self.floor_db += (block - self.floor_db) * _alpha(dt, self._fall if block < self.floor_db else self._rise)
        self.floor_db = max(self.floor_db, self.min_db)
        raw = (self.db - self.floor_db - self._margin) / self._span if self._span > 0 else 0.0
        self.value = min(1.0, max(0.0, raw))
        return self.value


def _open_stream(device, samplerate, channels, blocksize, callback):
    """The real input stream. device "" = the system default."""
    return sd.InputStream(device=device or None, samplerate=samplerate, channels=channels,
                          blocksize=blocksize, dtype="int16", callback=callback)


class Mic:
    """One microphone. Opens lazily, reopens after errors, never raises."""

    def __init__(self, cfg: dict, stream_factory=None, clock=time.monotonic):
        self._device = cfg["device"]
        self._rate = cfg["sample_rate"]
        self._channels = cfg["channels"]
        self._channel = min(max(cfg["channel"], 0), self._channels - 1)
        self._block = cfg["block"]
        self._retry = cfg["retry_seconds"]
        self._silent = cfg["silent_seconds"]
        self._reinit = stream_factory is None          # PortAudio is only re-listed for the real thing
        self._factory = stream_factory or _open_stream
        self._clock = clock
        self.level = Level(cfg)
        self._blocks = collections.deque(maxlen=64)    # (mean_square, frames) only: no samples are kept
        self._stream = None
        self._tried = False
        self._next_try = 0.0
        self._opened_at = 0.0
        self._last_block = None
        self.errors = 0
        self.callback_errors = 0
        self.overflows = 0
        self.last_error = ""

    def _callback(self, indata, frames, time_info, status):
        """Audio thread: block -> (mean square, frames), then the samples are dropped. Never raises."""
        try:
            if getattr(status, "input_overflow", False):
                self.overflows += 1
            x = indata[:, self._channel].astype(np.float32) / 32768.0
            self._blocks.append((float(np.mean(x * x)), int(frames)))
        except Exception:
            self.callback_errors += 1

    def _close_quietly(self) -> None:
        stream, self._stream = self._stream, None
        self._blocks.clear()
        self._last_block = None
        if stream is not None:
            for name in ("abort", "stop", "close"):
                try:
                    getattr(stream, name)()
                except Exception:
                    pass

    def _fail(self, exc) -> None:
        self.errors += 1
        self.last_error = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
        self._close_quietly()
        self._next_try = self._clock() + self._retry

    def _open(self) -> None:
        if self._reinit and sd is None:
            raise RuntimeError(IMPORT_ERROR)
        if self._tried and self._reinit:                # a card plugged in later is only listed after this
            for step in ("_terminate", "_initialize"):  # separate tries: a failed terminate must not skip initialise
                try:
                    getattr(sd, step)()
                except Exception:
                    pass
        self._tried = True
        stream = self._factory(self._device, self._rate, self._channels, self._block, self._callback)
        self._stream = stream
        self._blocks.clear()
        self._opened_at = self._clock()
        stream.start()

    def poll(self) -> float | None:
        """The current value, or None when the microphone is not delivering."""
        try:
            now = self._clock()
            if self._stream is None:
                if now < self._next_try:
                    return None
                self._open()
            while self._blocks:
                mean_square, frames = self._blocks.popleft()
                self._last_block = now
                self.last_error = ""
                self.level.feed(mean_square, frames / self._rate)
            if now - max(self._opened_at, self._last_block or 0.0) > self._silent:
                raise TimeoutError("silent")
            return self.level.value if self._last_block is not None else None
        except Exception as exc:                       # includes ImportError / PortAudioError
            self._fail("silent" if isinstance(exc, TimeoutError) else exc)
            return None

    @property
    def online(self) -> bool:
        """A block arrived within silent_seconds."""
        try:
            return (self._stream is not None and self._last_block is not None
                    and self._clock() - self._last_block <= self._silent)
        except Exception:
            return False

    def readings(self) -> dict:
        try:
            return {"mic": self.online, "mic_level": round(self.level.value, 3),
                    "mic_db": round(self.level.db, 1), "mic_floor_db": round(self.level.floor_db, 1),
                    "mic_errors": self.errors + self.callback_errors, "mic_overflows": self.overflows,
                    "mic_error": self.last_error}
        except Exception:
            return {"mic": False}

    def close(self) -> None:
        try:
            self._close_quietly()
        except Exception:
            pass


# ---------------------------------------------------------------- command line

def _dbfs(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-9))


def list_devices() -> int:
    if sd is None:
        print(IMPORT_ERROR)
        return 1
    try:
        devices = sd.query_devices()
    except Exception as exc:
        print(f"Cannot list devices: {type(exc).__name__}: {exc}")
        return 1
    found = False
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            found = True
            name = d["name"].encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8")
            print(f"{i}: {name} | {d['max_input_channels']} input channels | default {d['default_samplerate']:g} Hz")
    if not found:
        print("No input devices found. Plug in the microphone and run this again.")
    return 0


def listen(args) -> int:
    """Print RMS (dBFS) and peak per channel once a second. Numbers only; nothing is saved."""
    if sd is None:
        print(IMPORT_ERROR)
        return 1
    n = args.channels
    lock = threading.Lock()
    acc = {"sq": np.zeros(n), "peak": np.zeros(n), "n": 0}

    def callback(indata, frames, time_info, status):
        x = indata.astype(np.float32) / 32768.0
        with lock:
            acc["sq"] += np.sum(x * x, axis=0)
            acc["peak"] = np.maximum(acc["peak"], np.max(np.abs(x), axis=0))
            acc["n"] += frames

    try:
        stream = _open_stream(args.device, args.rate, n, args.block, callback)
        stream.start()
    except Exception as exc:
        print(f"Cannot open the microphone: {type(exc).__name__}: {exc}")
        return 1
    print(f"Listening to {args.device or 'the default device'}, {n} channels at {args.rate} Hz "
          f"for {args.seconds:g} s. Ctrl+C stops early.")
    rms_sum, peak_max, seconds = np.zeros(n), np.full(n, -math.inf), 0
    start = time.monotonic()
    try:
        while time.monotonic() - start < args.seconds:
            time.sleep(1.0)
            with lock:
                frames, sq, peak = acc["n"], acc["sq"].copy(), acc["peak"].copy()
                acc["sq"][:], acc["peak"][:], acc["n"] = 0, 0, 0
            if not frames:
                print("no audio arrived this second")
                continue
            rms = np.array([_dbfs(math.sqrt(v / frames)) for v in sq])
            pk = np.array([_dbfs(v) for v in peak])
            seconds += 1
            rms_sum += rms
            peak_max = np.maximum(peak_max, pk)
            print(f"{time.monotonic() - start:5.1f} s  " + "  ".join(
                f"ch{c}: {rms[c]:6.1f} / {pk[c]:6.1f}" for c in range(n)) + "   (RMS / peak dBFS)")
    except KeyboardInterrupt:
        pass
    finally:
        try:
            stream.abort()
            stream.close()
        except Exception:
            pass
    if seconds:
        print("\nAverage RMS and highest peak per channel (dBFS):")
        for c in range(n):
            print(f"ch{c}: {rms_sum[c] / seconds:6.1f}  peak {peak_max[c]:6.1f}")
    else:
        print("\nNo audio arrived. Check the device name (--list) and the cable.")
    return 0


def main() -> None:
    try:
        import common
        cfg = common.load_config()["mic"]
    except Exception as exc:
        cfg = {"device": "", "channels": 2, "sample_rate": 16000, "block": 1600}
        print(f"Could not read [mic] from config.toml ({type(exc).__name__}: {exc}); using built-in defaults.")
    p = argparse.ArgumentParser(description="mic: bench diagnostic for the microphone")
    p.add_argument("--list", action="store_true", help="list input devices and exit")
    p.add_argument("--device", default=cfg["device"], help="part of the device's name (default [mic] device)")
    p.add_argument("--channels", type=int, default=cfg["channels"], help="channels to open (default [mic] channels)")
    p.add_argument("--rate", type=int, default=cfg["sample_rate"], help="sample rate (default [mic] sample_rate)")
    p.add_argument("--block", type=int, default=cfg["block"], help="frames per block (default [mic] block)")
    p.add_argument("--seconds", type=float, default=10.0, help="how long to listen (default 10)")
    args = p.parse_args()
    sys.exit(list_devices() if args.list else listen(args))


if __name__ == "__main__":
    main()
