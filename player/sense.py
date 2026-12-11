"""sense: hardware inputs -> `input` messages for state: the debug page's `sim`, the radars and the microphone."""

import math
import sys
import time

import common
import mic
import radar
import vitals

FIELDS = ("play", "knob", "mic", "voice", "body")


def _body_point(unit: dict, target: dict) -> list[float]:
    """One LD2450 target (radar frame, mm) -> [x, y] in body coordinates, metres."""
    theta = math.radians(unit.get("facing", 0))
    fx, fy = math.sin(theta), math.cos(theta)       # forward
    rx, ry = math.cos(theta), -math.sin(theta)      # right
    sideways = -target["x"] if unit.get("flip_x", False) else target["x"]
    ahead = target["y"]
    x = unit.get("x", 0) + ahead * fx + sideways * rx
    y = unit.get("y", 0) + ahead * fy + sideways * ry
    return [round(x / 1000, 2), round(y / 1000, 2)]


def combine(units: list[dict], latest: dict, online: set, cfg: dict) -> dict | None:
    """The `radar` object for state, or None when no unit is online. latest: unit name -> last reading."""
    names = [u["name"] for u in units if u["name"] in online]
    if not names:
        return None
    present = 0
    people = []
    for unit in units:
        if unit["name"] not in online:
            continue
        reading = latest.get(unit["name"])
        if unit["kind"] == "ld2410c":
            if reading and reading.get("state", 0) != 0:   # the distances are stale when state is 0
                present = 1
        elif reading:
            present = 1
            for target in reading:
                point = _body_point(unit, target)
                if all(math.hypot(point[0] - p[0], point[1] - p[1]) >= cfg["merge_m"] for p in people):
                    people.append(point)
    return {"present": present, "people": people, "online": names}


class Radars:
    """All configured radar ports: polls them, remembers the latest reading, reports changes."""

    QUIET = 60.0       # seconds: at most one status line per unit in this time

    def __init__(self, cfg: dict, port_factory=radar.Port, clock=time.monotonic):
        self.cfg = cfg["radar"]
        self.clock = clock
        self.units = []
        self.ports = {}
        units = self.cfg["units"]
        if not isinstance(units, list):
            print(f"sense: [radar] units must be a list, got {units!r}; no radars", flush=True)
            units = []
        for unit in units:
            try:
                name = unit["name"]
                if name in self.ports:
                    raise ValueError(f"duplicate name {name!r}")
                clean = {"name": name, "kind": unit["kind"],
                         "x": float(unit.get("x", 0)), "y": float(unit.get("y", 0)),
                         "facing": float(unit.get("facing", 0)), "flip_x": bool(unit.get("flip_x", False))}
                if not all(math.isfinite(clean[k]) for k in ("x", "y", "facing")):
                    raise ValueError("x, y and facing must be finite")
                self.ports[name] = port_factory(unit["port"], unit["kind"], self.cfg)
                self.units.append(clean)
            except Exception as exc:                    # missing key, unknown kind, bad value
                print(f"sense: radar unit {unit!r} skipped ({type(exc).__name__}: {exc})", flush=True)
        self.latest = {}
        self.online = set()
        self._ever = set()          # units that have been online at least once
        self._said = {}             # (unit, "state" or "error") -> clock of its last printed line
        self._shown = {}            # unit -> the online state its last printed line announced

    def _say(self, name: str, topic: str, text: str) -> bool:
        """Print unless this unit said something on this topic within QUIET seconds. True if printed."""
        now = self.clock()
        if now - self._said.get((name, topic), -math.inf) < self.QUIET:
            return False
        self._said[(name, topic)] = now
        print(text, flush=True)
        return True

    def tick(self) -> dict | None:
        """Poll every port once. Returns the `radar` object, or None when none is online."""
        for name, port in self.ports.items():
            try:
                readings = port.poll()
                if readings:
                    self.latest[name] = readings[-1]   # a dict (ld2410c) or one frame's target list (ld2450)
                is_online = port.online
            except Exception:                           # a port never raises, but sense must not stop
                is_online = False
            if is_online:
                self.online.add(name)
                self._ever.add(name)
            else:
                self.online.discard(name)
            if is_online != self._shown.get(name, False):    # the log is out of date: say it when allowed
                text = "online" if is_online else f"offline ({port.last_error or 'no frames'})"
                if self._say(name, "state", f"sense: radar {name} {text}"):
                    self._shown[name] = is_online
            if not is_online:
                self.latest.pop(name, None)             # never reuse a reading from before the gap
                if name not in self._ever and port.last_error:
                    self._say(name, "error", f"sense: radar {name} not working ({port.last_error})")
        try:
            return combine(self.units, self.latest, self.online, self.cfg)
        except Exception:
            return None

    def readings(self) -> dict:
        if not self.ports:
            return {}
        return {"radar": {n: n in self.online for n in self.ports},
                "radar_errors": sum(p.errors for p in self.ports.values())}

    def close(self) -> None:
        for port in self.ports.values():
            port.close()


class Room:
    """The microphone as an `input` source: `mic` at send_hz while online, one fallback when it drops."""

    QUIET = 60.0       # seconds: at most one status line per topic in this time

    def __init__(self, cfg: dict, mic_factory=mic.Mic, clock=time.monotonic):
        send_hz = cfg["mic"]["send_hz"]
        if not send_hz > 0:
            raise ValueError(f"[mic] send_hz must be above 0, got {send_hz!r}")
        self.mic = mic_factory(cfg["mic"])
        self.clock = clock
        self._every = 1.0 / send_hz
        self._next_send = 0.0
        self._fallback = cfg["state"]["room_start"]
        self._online = False
        self._ever = False          # has been online at least once
        self._said = {}             # "online" / "offline" / "error" -> clock of its last printed line
        self._shown = False         # the online state the last printed line announced

    def _say(self, topic: str, text: str) -> bool:
        """Print unless this topic said something within QUIET seconds. True if printed."""
        now = self.clock()
        if now - self._said.get(topic, -math.inf) < self.QUIET:
            return False
        self._said[topic] = now
        print(text, flush=True)
        return True

    def tick(self) -> dict | None:
        """Poll the microphone once. Returns the fields to put in an `input` message, or None."""
        try:
            value = self.mic.poll()
        except Exception:                               # a mic never raises, but sense must not stop
            value = None
        now = self.clock()
        is_online = value is not None
        error = getattr(self.mic, "last_error", "")
        if is_online != self._shown:                    # the log is out of date: say it when allowed
            text = "online" if is_online else f"offline ({error or 'no audio'})"
            if self._say("online" if is_online else "offline", f"sense: microphone {text}"):
                self._shown = is_online
        if not is_online and not self._ever and error:
            self._say("error", f"sense: mic not working ({error})")
        was_online, self._online = self._online, is_online
        if not is_online:
            if was_online:
                return {"mic": self._fallback}          # do not leave the room frozen at the last loudness
            return None
        self._ever = True
        if now < self._next_send:
            return None
        self._next_send += self._every
        if self._next_send < now:                       # fell behind: do not burst to catch up
            self._next_send = now + self._every
        return {"mic": round(value, 3)}

    def readings(self) -> dict:
        return self.mic.readings()

    def close(self) -> None:
        self.mic.close()


def make_room(cfg: dict, mic_factory=mic.Mic) -> Room | None:
    """A Room when [mic] enabled is true; otherwise no microphone object at all. Bad config: no mic, one line."""
    try:
        return Room(cfg, mic_factory) if cfg["mic"]["enabled"] else None
    except Exception as exc:
        print(f"sense: microphone skipped ({type(exc).__name__}: {exc})", flush=True)
        return None


def main() -> None:
    cfg = common.load_config(common.parse_mode("sense: hardware inputs"))
    try:
        bus = common.Bus(cfg, "sense")
    except OSError:
        print(f"sense: port {cfg['net']['sense']} is taken, is it already running?", flush=True)
        sys.exit(1)
    radars = Radars(cfg)
    room = make_room(cfg)
    body = vitals.Vitals(cfg["vitals"]) if cfg["vitals"]["enabled"] and cfg["vitals"]["port"] else None
    send_every = 1.0 / cfg["radar"]["send_hz"]
    next_send = 0.0
    print(f"sense: running ({len(radars.ports)} radar units, microphone {'on' if room else 'off'})", flush=True)
    try:
        while True:
            for msg in bus.recv():
                if msg["type"] == "sim":
                    fields = {k: msg[k] for k in FIELDS if k in msg}
                    if fields:
                        bus.send("state", {"type": "input", **fields})
            seen = radars.tick()
            if seen is not None and time.monotonic() >= next_send:
                next_send += send_every
                if next_send < time.monotonic():        # fell behind: do not burst to catch up
                    next_send = time.monotonic() + send_every
                bus.send("state", {"type": "input", "radar": seen})
            felt = body.tick() if body else None
            if felt is not None:
                bus.send("state", {"type": "input", "body": felt})
            heard = room.tick() if room else None
            if heard is not None:
                bus.send("state", {"type": "input", **heard})
            bus.alive(**radars.readings(), **(room.readings() if room else {}), **(body.readings() if body else {}))
            time.sleep(cfg["net"]["poll_seconds"])
    except KeyboardInterrupt:
        pass
    finally:
        radars.close()
        if room:
            room.close()
        if body:
            body.close()
        bus.close()


if __name__ == "__main__":
    main()
