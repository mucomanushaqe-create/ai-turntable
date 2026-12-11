"""Shared by every program: the config file and the local message bus."""

import argparse
import json
import socket
import sys
import time
import tomllib
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ("live", "demo")


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(mode: str | None = None) -> dict:
    """Read config.toml and fold the chosen mode's overrides, then on Linux the [pi] ones, into the shared tables."""
    with open(ROOT / "config.toml", "rb") as f:
        raw = tomllib.load(f)
    mode = mode or raw["mode"]
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    shared = {k: v for k, v in raw.items() if k not in MODES and k != "pi"}
    cfg = _merge(shared, raw.get(mode, {}))
    if sys.platform == "linux":            # the Raspberry Pi; the laptop is Windows
        cfg = _merge(cfg, raw.get("pi", {}))
    cfg["mode"] = mode
    return cfg


def parse_mode(description: str) -> str | None:
    """The one command-line option every program takes."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mode", choices=MODES, help="defaults to `mode` in config.toml")
    return parser.parse_args().mode


class Failures:
    """Counts exceptions a program chose to survive and keeps them from being silent.

    note() is cheap and may be called from any thread (it never prints). report() prints the
    pending line from a thread that may print: the first failure, then at most once a minute."""

    def __init__(self, name: str, every: float = 60.0):
        self.name = name
        self.count = 0
        self._every = every
        self._next = 0.0
        self._pending = None

    def note(self) -> None:
        """Call inside an `except` block."""
        self.count += 1
        now = time.monotonic()
        if now >= self._next:
            self._next = now + self._every
            kind, value, _ = sys.exc_info()
            last = traceback.format_exception_only(kind, value)[-1].strip()
            self._pending = f"{self.name}: error #{self.count}: {last}"

    def report(self) -> None:
        line, self._pending = self._pending, None
        if line:
            print(line, flush=True)


class Bus:
    """Fire-and-forget JSON over local UDP. Neither send nor recv ever raises."""

    def __init__(self, cfg: dict, name: str | None = None):
        """Bind the port named `name` in [net]. With name=None the bus can only send."""
        self.name = name
        self._net = cfg["net"]
        self._host = self._net["host"]
        # Sending and receiving use separate sockets: on Windows, a datagram sent to a
        # closed port comes back as an error on the socket that sent it.
        self._tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rx = None
        self._last_alive = 0.0
        if name is not None:
            self._rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._rx.bind((self._host, self._net[name]))
            self._rx.setblocking(False)

    def send(self, to: str | list[str], msg: dict) -> None:
        """Send `msg` to one or more programs by name. Absent receivers are ignored."""
        data = json.dumps({"t": time.time(), **msg}).encode()
        for target in [to] if isinstance(to, str) else to:
            try:
                self._tx.sendto(data, (self._host, self._net[target]))
            except (OSError, KeyError, TypeError):   # absent receiver, unknown name
                pass

    def recv(self) -> list[dict]:
        """Return every message waiting, oldest first. Malformed ones are dropped."""
        out = []
        while self._rx is not None:
            try:
                data, _ = self._rx.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break          # a socket error that persists would otherwise spin here
            try:
                msg = json.loads(data)
            except ValueError:
                continue
            if isinstance(msg, dict) and "type" in msg:
                out.append(msg)
        return out

    def alive(self, **readings) -> None:
        """Tell the debug page this program is running. Call freely; sends once a second."""
        now = time.monotonic()
        if now - self._last_alive >= 1.0:
            self._last_alive = now
            self.send("debug", {"type": "alive", "name": self.name, **readings})

    def close(self) -> None:
        self._tx.close()
        if self._rx is not None:
            self._rx.close()
