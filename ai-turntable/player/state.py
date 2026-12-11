"""state: turns inputs into the shared state and sends it out. Records reactions."""

import json
import math
import sys
import time

import common

TARGETS = ["music", "light", "record", "arm", "debug"]


def _num(value, lo=0.0, hi=1.0):
    """A finite number clipped to [lo, hi], or None if value is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value):
            return None
        return min(max(float(value), lo), hi)
    except OverflowError:                  # an int too big for a float
        return None


def _blend(dt, tau):
    """Fraction of the gap closed in dt seconds by a first-order filter."""
    return 1.0 if tau <= 0 else 1.0 - math.exp(-dt / tau)


class StateEngine:
    def __init__(self, cfg: dict):
        s = cfg["state"]
        self.cfg = s
        self.radar_cfg = cfg["radar"]
        self.mode = cfg.get("mode", "live")
        self.reactions_path = common.ROOT / s["reactions_file"]
        self.room = self.follow = self.slow = _num(s["room_start"]) or 0.0
        presence = _num(s["presence_start"])
        self.presence = 1.0 if presence is None else presence
        self.manual_presence = self.presence    # what the debug page or presence_start gives
        self.radar_present = 0.0
        self.people = []
        self._radar_age = None                  # seconds since the last radar message; None = never
        self.voice = None                       # the last valid `voice` input, or None
        self._voice_age = 0.0
        # dominance, the body (heart, breathing) and movement
        self.dominance = self.dfollow = 0.5
        self.body = None                        # the last valid `body` input, or None
        self._body_age = 0.0
        self._norms = {}                        # name -> [mean, var, seconds seen]: running baselines for body and motion
        self.motion = None                      # {"speed": 0...1, "approach": 0...1} relative readings, or None
        self._radar_new = False
        self._near = None                       # (time, [x, y], distance) of the nearest person at the last radar message
        self.volume = _num(s["volume_start"]) or 0.0
        self.sparkle = bool(s["sparkle_start"])
        self.acrylic = bool(s["acrylic_start"])
        self.awake = 0
        self.awake_level = 0.0
        self.energy = self.follow
        self.tone = self.tfollow = self.tslow = 0.5
        self.tone_override = None
        self.pin = None                # (energy, tone) shown instead of the filters' own, or None
        self.phase = 0.0
        self.phase_override = None
        self._phase_ready = False
        self._elapsed = 0.0            # demo clock, summed from dt
        self._clock = 0.0              # last clock given to step
        self._stay_left = None         # seconds until a "stay" is recorded
        self._knob_dir = 0             # direction of the volume gesture in progress
        self._knob_last = None         # clock of its latest turn

    # ---- inputs -------------------------------------------------------

    def set(self, **inputs) -> None:
        if "room" in inputs and (v := _num(inputs["room"])) is not None:
            self.room = v
        if "presence" in inputs and (v := _num(inputs["presence"])) is not None:
            self.manual_presence = v
        if "phase" in inputs:
            self.phase_override = _num(inputs["phase"])   # None (or junk) hands it back
        if "tone" in inputs:
            self.tone_override = _num(inputs["tone"])     # None (or junk) hands it back to the voice
        if "pin" in inputs:
            self.pin = self._pin(inputs["pin"])           # None (or anything invalid) lets the filters show
        if "awake" in inputs and (v := _num(inputs["awake"])) is not None:
            self._set_awake(1 if v >= 0.5 else 0)
        if "volume" in inputs and (v := _num(inputs["volume"])) is not None:
            self.volume = v
        if "sparkle" in inputs:
            self.sparkle = bool(inputs["sparkle"])
        if "acrylic" in inputs:
            self.acrylic = bool(inputs["acrylic"])

    def event(self, **inputs) -> None:
        if inputs.get("play") not in (None, 0, False):
            self._set_awake(0 if self.awake else 1)
            self._touched()
        knob = _num(inputs.get("knob"), -1000, 1000)
        if knob is not None and int(knob):
            self._turn(int(knob))
        if (v := _num(inputs.get("mic"))) is not None:
            self.room = v
        if "radar" in inputs:
            self._radar(inputs["radar"])
        if "voice" in inputs:
            self._voice(inputs["voice"])
        if "body" in inputs:
            self._body(inputs["body"])

    @staticmethod
    def _pin(pin):
        """(energy, tone) from {"energy", "tone"}, each clipped to 0…1 by _num; None unless both are numbers."""
        if not isinstance(pin, dict):
            return None
        energy, tone = _num(pin.get("energy")), _num(pin.get("tone"))
        return None if energy is None or tone is None else (energy, tone)

    def _voice(self, voice) -> None:
        if not isinstance(voice, dict):
            return
        keys = ("arousal", "valence", "conf")
        if isinstance(voice.get("acoustic"), dict) and not any(k in voice for k in keys):
            got = {}                            # acoustic only (no model): shown, but it moves neither energy nor tone
        else:
            got = {k: _num(voice.get(k)) for k in keys}
            if "dominance" in voice:            # optional third model output
                got["dominance"] = _num(voice.get("dominance"))
        got["seconds"] = _num(voice.get("seconds"), 0.0, 1e9)
        if got["seconds"] is not None and voice["seconds"] < 0:
            got["seconds"] = None               # clipping would turn a negative length into 0: reject it
        if any(v is None for v in got.values()):
            return                              # anything missing or invalid: ignore the whole message
        if isinstance(voice.get("acoustic"), dict):
            got["acoustic"] = voice["acoustic"]     # only passed on for the debug page; nothing in state reads it
        self.voice = got
        self._voice_age = 0.0

    def _body(self, body) -> None:
        """{"heart_bpm"?, "breath_bpm"?, ...}: keep the plausible ones; ignore the message if none is."""
        if not isinstance(body, dict):
            return
        got = {}
        if (v := _num(body.get("heart_bpm"), 30, 220)) is not None and v == body.get("heart_bpm"):
            got["heart_bpm"] = v
        if (v := _num(body.get("breath_bpm"), 3, 60)) is not None and v == body.get("breath_bpm"):
            got["breath_bpm"] = v
        if got:
            self.body = got
            self._body_age = 0.0

    def _relative(self, name: str, x: float, dt: float, floor: float) -> tuple[float, float]:
        """x against its own running baseline -> (0...1 with 0.5 = usual, trust 0...1). Baseline time constant
        [state] body_baseline_tau; spreads below `floor` count as `floor`."""
        s = self.cfg
        n = self._norms.get(name)
        if n is None:
            self._norms[name] = n = [x, floor * floor, 0.0]
        z = (x - n[0]) / max(math.sqrt(n[1]), floor)
        a = _blend(dt, s["body_baseline_tau"])
        d = x - n[0]
        n[0] += a * d
        n[1] = (1 - a) * (n[1] + a * d * d)
        n[2] += dt
        span = s["body_span_sd"]
        return min(max(0.5 + z / (2 * span), 0.0), 1.0), min(n[2] / max(s["body_baseline_tau"], 1e-6), 1.0)

    def _radar(self, radar) -> None:
        if not isinstance(radar, dict):
            return
        present = _num(radar.get("present"))
        people = []
        raw = radar.get("people")
        for p in raw if isinstance(raw, (list, tuple)) else []:
            if (isinstance(p, (list, tuple)) and len(p) == 2
                    and (x := _num(p[0], -1e9, 1e9)) is not None and (y := _num(p[1], -1e9, 1e9)) is not None):
                people.append([x, y])
        if present is None:
            return                              # no usable `present`: ignore the whole message
        self.radar_present = present
        self.people = people[:16]
        self._radar_age = 0.0
        self._radar_new = True

    def _set_awake(self, awake: int) -> None:
        if awake == self.awake:
            return
        self.awake = awake
        if awake:
            self._stay_left = self.cfg["stay_seconds"]
        else:
            self._stay_left = None
            self._react("lift")

    def _touched(self) -> None:
        if self.awake:
            self._stay_left = self.cfg["stay_seconds"]

    def _turn(self, knob: int) -> None:
        self.volume = min(max(self.volume + knob * self.cfg["volume_step"], 0.0), 1.0)
        self._touched()
        direction = 1 if knob > 0 else -1
        window = self.cfg["knob_gesture_seconds"]
        same = (direction == self._knob_dir and self._knob_last is not None
                and self._clock - self._knob_last <= window)
        if not same:
            self._react("volume_up" if direction > 0 else "volume_down")
        self._knob_dir, self._knob_last = direction, self._clock

    # ---- time ---------------------------------------------------------

    def _phase_target(self) -> float:
        if self.phase_override is not None:
            return self.phase_override
        s = self.cfg
        if self.mode == "demo":
            day = max(s["day_seconds"], 1e-6)
            return (self._elapsed % day) / day
        lt = time.localtime(self._clock)
        hour = lt.tm_hour + lt.tm_min / 60 + lt.tm_sec / 3600
        if not s["day_start_hour"] <= hour <= s["day_end_hour"]:
            return 1.0
        return (hour - s["day_start_hour"]) / (s["day_end_hour"] - s["day_start_hour"])

    def step(self, dt: float, clock: float) -> dict:
        s = self.cfg
        dt = max(dt, 0.0) if isinstance(dt, (int, float)) and math.isfinite(dt) else 0.0
        self._clock = clock
        self._elapsed += dt

        self._voice_age += dt
        self._body_age += dt
        r = self.radar_cfg
        fresh = False
        if self._radar_age is not None:
            self._radar_age += dt
            fresh = self._radar_age <= r["timeout_seconds"]
        if fresh:      # follow the radar, slowly; otherwise the manual value applies at once
            tau = r["presence_rise_tau"] if self.radar_present > self.presence else r["presence_fall_tau"]
            self.presence += (self.radar_present - self.presence) * _blend(dt, tau)
            self.presence = min(max(self.presence, 0.0), 1.0)
        else:
            self.people = []
            self.presence = self.manual_presence

        target = self._phase_target()
        if self._phase_ready:
            self.phase += (target - self.phase) * _blend(dt, s["phase_tau"])
        else:
            self.phase, self._phase_ready = target, True
        self.phase = min(max(self.phase, 0.0), 1.0)

        # a voice reading weighs in by its confidence, and fades with age
        w = we = 0.0                  # w for the tone, we for energy: energy lets go sooner
        modelled = self.voice is not None and "conf" in self.voice      # an acoustic-only reading has no conf: it weighs nothing
        if modelled:
            w = self.voice["conf"] * math.exp(-self._voice_age / max(s["voice_hold_seconds"], 1e-6))
            we = self.voice["conf"] * math.exp(-self._voice_age / max(s["voice_energy_hold_seconds"], 1e-6))
        room = self.room
        if modelled:
            room = room + s["voice_energy"] * (self.voice["arousal"] - 0.5) * we
        acoustic = self.voice.get("acoustic") if self.voice is not None else None
        if not isinstance(acoustic, dict):
            acoustic = {}
        hold_e = math.exp(-self._voice_age / max(s["voice_energy_hold_seconds"], 1e-6))
        hold_t = math.exp(-self._voice_age / max(s["voice_hold_seconds"], 1e-6))
        ac_conf = _num(acoustic.get("conf")) or 0.0
        if not modelled and (v := _num(acoustic.get("arousal"))) is not None:   # Pi: the acoustic reading stands in
            room = room + s["acoustic_energy"] * (v - 0.5) * ac_conf * hold_e

        # the body: heart and breathing against their own baselines
        body_fresh = self.body is not None and self._body_age <= s["body_timeout_seconds"]
        if body_fresh:
            vals, trusts = [], []
            for key, floor in (("heart_bpm", s["heart_sd_floor"]), ("breath_bpm", s["breath_sd_floor"])):
                if key in self.body:
                    v, t = self._relative(key, self.body[key], dt, floor)
                    vals.append(v); trusts.append(t)
            if vals:
                conf = s["cold_trust"] + (1 - s["cold_trust"]) * min(trusts)
                room = room + s["body_energy"] * (sum(vals) / len(vals) - 0.5) * conf

        # movement from the radar's positions: speed of the nearest person, and approach
        if fresh and self._radar_new and self.people:
            p = min(self.people, key=lambda q: math.hypot(*q))
            dist = math.hypot(*p)
            if self._near is not None and self._elapsed - self._near[0] > 1e-3:
                gap = self._elapsed - self._near[0]
                speed = math.hypot(p[0] - self._near[1][0], p[1] - self._near[1][1]) / gap
                sp, t = self._relative("speed", speed, gap, s["speed_sd_floor"])
                approach = (self._near[2] - dist) / gap               # metres per second toward the object
                ap = min(max(0.5 + approach / (2 * s["approach_full_mps"]), 0.0), 1.0)
                self.motion = {"speed": sp, "approach": ap, "trust": t}
            self._near = (self._elapsed, p, dist)
        elif not fresh or not self.people:
            self.motion, self._near = None, None
        self._radar_new = False
        if self.motion is not None:
            conf = s["cold_trust"] + (1 - s["cold_trust"]) * self.motion["trust"]
            room = room + s["motion_energy"] * (self.motion["speed"] - 0.5) * conf
        room = min(max(room, 0.0), 1.0)
        self.follow += (room - self.follow) * _blend(dt, s["follow_tau"])
        self.slow += (room - self.slow) * _blend(dt, s["guide_tau"])
        goal = s["goal_morning"] + (s["goal_night"] - s["goal_morning"]) * self.phase
        self.energy = min(max(self.follow - s["lead"] * (self.slow - goal), 0.0), 1.0)

        if self.tone_override is not None:
            heard = self.tone_override
        elif modelled:
            heard = 0.5 + (self.voice["valence"] - 0.5) * w
        else:
            heard = 0.5
        self.tfollow += (heard - self.tfollow) * _blend(dt, s["tone_follow_tau"])
        self.tslow += (heard - self.tslow) * _blend(dt, s["tone_guide_tau"])
        tgoal = s["tone_morning"] + (s["tone_night"] - s["tone_morning"]) * self.phase
        self.tone = min(max(self.tfollow - s["tone_lead"] * (self.tslow - tgoal), 0.0), 1.0)

        # dominance: a confidence-weighted average of its sources, then followed.
        # No time-of-day guidance: there is no research for a target, so it only follows.
        dw = s["dominance_weights"]
        parts = []
        if modelled and (v := _num(self.voice.get("dominance"))) is not None:
            parts.append((v, dw["model"] * self.voice["conf"] * hold_t))
        if (v := _num(acoustic.get("dominance"))) is not None:
            parts.append((v, dw["acoustic"] * ac_conf * hold_t))
        if self.motion is not None:
            parts.append((self.motion["approach"], dw["approach"] * (s["cold_trust"] + (1 - s["cold_trust"]) * self.motion["trust"])))
        total = sum(c for _, c in parts)
        heard_d = 0.5 + sum(c * (v - 0.5) for v, c in parts) / max(total, 1.0)
        self.dfollow += (heard_d - self.dfollow) * _blend(dt, s["dominance_follow_tau"])
        self.dominance = min(max(self.dfollow, 0.0), 1.0)

        if self.awake:
            self.awake_level = min(self.awake_level + dt / max(s["wake_seconds"], 1e-6), 1.0)
        else:
            self.awake_level = max(self.awake_level - dt / max(s["sleep_seconds"], 1e-6), 0.0)

        if self._stay_left is not None:
            self._stay_left -= dt
            if self._stay_left <= 0:
                self._stay_left = None
                self._react("stay")

        energy, tone = self._shown()
        return {
            "seq": 0,   # the sender fills this in; the engine keeps no count
            "mode": self.mode,
            "awake": self.awake,
            "awake_level": self.awake_level,
            "energy": energy,
            "tone": tone,
            "dominance": self.dominance,
            "presence": self.presence,
            "phase": self.phase,
            "style": s["style"],
            "volume": self.volume,
            "sparkle": self.sparkle,
            "acrylic": self.acrylic,
            "room": self.room,
            "pin": None if self.pin is None else {"energy": self.pin[0], "tone": self.pin[1]},
            "people": [list(p) for p in self.people],
            "voice": None if self.voice is None else {**self.voice, "age": self._voice_age},
            "body": None if self.body is None else {**self.body, "age": self._body_age},
            "motion": None if self.motion is None else {k: round(v, 3) for k, v in self.motion.items()},
        }

    # ---- reactions ----------------------------------------------------

    def _shown(self) -> tuple:
        """(energy, tone) as sent out: the pin if there is one, else what the filters hold."""
        return self.pin if self.pin is not None else (self.energy, self.tone)

    def _react(self, kind: str) -> None:
        energy, tone = self._shown()
        row = {"t": self._clock, "kind": kind, "energy": energy, "tone": tone, "phase": self.phase,
               "presence": self.presence, "volume": self.volume, "style": self.cfg["style"]}
        try:
            self.reactions_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.reactions_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass


def main() -> None:
    cfg = common.load_config(common.parse_mode("state: inputs -> shared state"))
    try:
        bus = common.Bus(cfg, "state")
    except OSError:
        print(f"state: port {cfg['net']['state']} is taken, is it already running?", flush=True)
        sys.exit(1)
    engine = StateEngine(cfg)
    period = 1.0 / cfg["state"]["rate_hz"]
    seq = 0
    poll = cfg["net"]["poll_seconds"]
    last = next_send = time.monotonic()
    print(f"state: running ({cfg['mode']}), {cfg['state']['rate_hz']} Hz", flush=True)
    try:
        while True:
            touched = False        # an input arrived: send now, do not wait for the tick
            for msg in bus.recv():
                fields = {k: v for k, v in msg.items() if k not in ("type", "t")}
                try:
                    if msg["type"] == "input":
                        engine.event(**fields)
                        if not fields or set(fields) - {"radar", "voice", "body"}:   # radar, voice or body alone waits for the next tick
                            touched = True
                    elif msg["type"] == "set":
                        engine.set(**fields)
                        touched = True
                except Exception:
                    pass   # odd message: drop it
            now = time.monotonic()
            if touched or now >= next_send:
                out = engine.step(now - last, time.time())
                last = now
                seq += 1
                out["seq"] = seq
                bus.send(TARGETS, {"type": "state", **out})
                if now >= next_send:   # an early send leaves the regular schedule alone
                    next_send += period
                if next_send < now:    # fell far behind: do not burst to catch up
                    next_send = now + period
            bus.alive(seq=seq)
            time.sleep(min(poll, max(next_send - time.monotonic(), 0.0)))
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()


if __name__ == "__main__":
    main()
