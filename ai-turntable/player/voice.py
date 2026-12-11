"""voice: what the person in the room sounds like -> `voice` readings for state.

Cuts the microphone into utterances, reads each with the emotion model and/or the acoustic features, sends one `input`. Audio stays in memory
and is dropped right after analysis; nothing is written, sent or logged except the small baseline file.
"""

import collections
import math
import os
import sys
import time

import numpy as np

import common
import mic
import voice_engine


class Voice:
    """The microphone, the segmenter and the reader. Opens lazily, reopens after errors, never raises."""

    QUIET = 60.0       # seconds: at most one status line per topic in this time

    def __init__(self, cfg: dict, reader, stream_factory=None, clock=time.monotonic):
        """cfg is the [voice] table. reader: voice_engine.Reader (or anything with ready, read, error, errors)."""
        self._device = cfg["device"]
        self._rate = cfg["sample_rate"]
        self._channels = cfg["channels"]
        self._channel = min(max(cfg["channel"], 0), self._channels - 1)
        self._block = cfg["block"]
        self._retry = cfg["retry_seconds"]
        self._silent = cfg["silent_seconds"]
        self._rest = cfg["rest_seconds"]
        self._reinit = stream_factory is None          # PortAudio is only re-listed for the real thing
        self._factory = stream_factory or mic._open_stream
        self._clock = clock
        self.reader = reader
        self.segmenter = voice_engine.Segmenter(cfg)
        self._queue = collections.deque(maxlen=max(1, math.ceil(cfg["queue_seconds"] * self._rate / self._block)))
        self._stream = None
        self._tried = False
        self._next_try = 0.0
        self._opened_at = 0.0
        self._last_cb = None
        self._online = False
        self._said = {}
        self._shown = False
        self._pending = collections.deque()             # segments cut but not analysed yet
        self._rest_until = -math.inf                    # no analysis starts before this time
        self.segments = 0
        self.skipped = 0            # segments dropped unanalysed because they came during the rest
        self.seconds = 0.0          # how long the last analysis took
        self.errors = 0
        self.callback_errors = 0
        self.last_error = ""

    def _callback(self, indata, frames, time_info, status):
        """Audio thread: copy the chosen channel into the queue (the oldest block drops when full). Never raises."""
        try:
            self._queue.append(indata[:, self._channel].astype(np.float32) / 32768.0)
            self._last_cb = self._clock()
        except Exception:
            self.callback_errors += 1

    def _say(self, topic: str, text: str) -> bool:
        """Print unless this topic said something within QUIET seconds. True if printed."""
        now = self._clock()
        if now - self._said.get(topic, -math.inf) < self.QUIET:
            return False
        self._said[topic] = now
        print(text, flush=True)
        return True

    def _close_quietly(self) -> None:
        stream, self._stream = self._stream, None
        self._queue.clear()
        self._last_cb = None
        if stream is not None:
            for name in ("abort", "stop", "close"):
                try:
                    getattr(stream, name)()
                except Exception:
                    pass

    def _fail(self, exc) -> None:
        self.errors += 1
        self.last_error = exc if isinstance(exc, str) else voice_engine.short_error(exc)
        self._close_quietly()
        self._next_try = self._clock() + self._retry

    def _open(self) -> None:
        if self._reinit and mic.sd is None:
            raise RuntimeError(mic.IMPORT_ERROR)
        if self._tried and self._reinit:                # a card plugged in later is only listed after this
            for step in ("_terminate", "_initialize"):
                try:
                    getattr(mic.sd, step)()
                except Exception:
                    pass
        self._tried = True
        stream = self._factory(self._device, self._rate, self._channels, self._block, self._callback)
        self._stream = stream
        self._queue.clear()
        self._opened_at = self._clock()
        stream.start()

    def _listen(self) -> list:
        """Check the stream and take what it delivered. Returns the audio blocks."""
        now = self._clock()
        if self._stream is None:
            if now < self._next_try:
                return []
            self._open()
        blocks = []
        while self._queue:
            blocks.append(self._queue.popleft())
        if blocks:
            self.last_error = ""
        if now - max(self._opened_at, self._last_cb or 0.0) > self._silent:
            raise TimeoutError("silent")
        return blocks

    def tick(self) -> list[dict]:
        """One pass: take audio, cut segments, analyse each. Returns the `voice` objects to send."""
        if not self.reader.ready:
            return []                                   # nothing to do with the audio: do not even open the card
        try:
            blocks = self._listen()
        except Exception as exc:                        # includes ImportError / PortAudioError
            self._fail("silent" if isinstance(exc, TimeoutError) else exc)
            blocks = []
        online = self.online
        if online != self._shown:                       # the log is out of date: say it when allowed
            text = "online" if online else f"offline ({self.last_error or 'no audio'})"
            if self._say("online" if online else "offline", f"voice: microphone {text}"):
                self._shown = online
        for block in blocks:
            self._pending.extend(self.segmenter.feed(block))
        if self._pending and self._clock() < self._rest_until:
            self.skipped += len(self._pending)          # duty limit: too soon after the last analysis, drop them
            self._pending.clear()
        if not self._pending:
            return []
        samples, snr_db = self._pending.popleft()       # at most one analysis per tick
        start = self._clock()
        try:
            heard = self.reader.read(samples, snr_db)
        except Exception:
            heard = None
        end = self._clock()
        self.seconds = end - start
        self._rest_until = end + self._rest
        self.segments += 1
        return [] if heard is None else [heard]         # the samples go out of scope here

    @property
    def online(self) -> bool:
        """A block arrived within silent_seconds."""
        try:
            return (self._stream is not None and self._last_cb is not None
                    and self._clock() - self._last_cb <= self._silent)
        except Exception:
            return False

    def readings(self) -> dict:
        try:
            return {"voice_mic": self.online, "voice_model": bool(getattr(self.reader, "has_model", self.reader.ready)),
                    "voice_segments": self.segments, "voice_skipped": self.skipped, "voice_seconds": round(self.seconds, 2),
                    "voice_acoustic": getattr(self.reader, "acoustic_status", "off"),
                    "voice_errors": self.errors + self.callback_errors + getattr(self.reader, "errors", 0),
                    "voice_error": self.last_error or getattr(self.reader, "error", "")}
        except Exception:
            return {"voice_mic": False}

    def close(self) -> None:
        try:
            self._close_quietly()
            self.reader.flush()
        except Exception:
            pass


def main() -> None:
    cfg = common.load_config(common.parse_mode("voice: speech -> voice readings"))
    v = cfg["voice"]
    try:
        bus = common.Bus(cfg, "voice")
    except OSError:
        print(f"voice: port {cfg['net']['voice']} is taken, is it already running?", flush=True)
        sys.exit(1)
    try:
        os.nice(v["nice"])
    except Exception:                                   # Windows has no nice; no permission is fine too
        pass
    reader = voice_engine.Reader(v, path=common.ROOT / v["baseline_file"])
    shell = Voice(v, reader)
    has_model = reader.has_model
    has_acoustic = reader.acoustic is not None and reader.acoustic.ready
    if reader.ready:
        on = [name for name, ok in (("model", has_model), ("acoustic", has_acoustic)) if ok]
        print(f"voice: running ({' + '.join(on)})", flush=True)
        if v["model"] and not has_model:
            print(f"voice: model not loaded ({reader.error}); looked for {common.ROOT / v['model']}", flush=True)
    else:
        why = reader.error if v["model"] else "model off"
        print(f"voice: nothing to listen with: {why}; acoustic: {reader.acoustic_status}. Not listening.", flush=True)
    try:
        while True:
            for heard in shell.tick():
                bus.send("state", {"type": "input", "voice": heard})
            bus.alive(**shell.readings())
            time.sleep(v["block"] / v["sample_rate"])   # audio arrives one block at a time
    except KeyboardInterrupt:
        pass
    finally:
        shell.close()
        bus.close()


if __name__ == "__main__":
    main()
