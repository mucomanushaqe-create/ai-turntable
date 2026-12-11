"""vitals: read heart rate and breathing rate from a Seeed MR60BHA2 60 GHz radar over a serial port.

Frame layout (from the ESPHome seeed_mr60bha2 component, which reads the same module):
    byte 0       0x01 header
    bytes 1-2    frame id, big-endian
    bytes 3-4    payload length, big-endian
    bytes 5-6    frame type, big-endian
    byte 7       header checksum = NOT(XOR of bytes 0..6)
    bytes 8..    payload
    last byte    payload checksum = NOT(XOR of the payload)
Types read here: 0x0A14 breathing rate, 0x0A15 heart rate, 0x0A16 distance (all little-endian float32),
0x0F09 person present (uint16). The module talks at 115200 baud, 8N1.

Not tested on hardware. The Seeed kit puts an ESP32 between the module and the outside; to read it from the Pi,
either wire the module's UART to a USB-serial adapter or run the ESP32 as a plain serial pass-through.
"""

import struct
import time

HEADER = 0x01
BREATH, HEART, DISTANCE, PRESENT = 0x0A14, 0x0A15, 0x0A16, 0x0F09
KNOWN = {BREATH, HEART, DISTANCE, PRESENT, 0x0A13, 0x0A04, 0x0A17, 0x0A29}
MAX_PAYLOAD = 256


def checksum(data: bytes) -> int:
    x = 0
    for b in data:
        x ^= b
    return (~x) & 0xFF


def make_frame(ftype: int, payload: bytes, fid: int = 0) -> bytes:
    """Build one frame (used by the tests and by anyone simulating the module)."""
    head = bytes([HEADER]) + struct.pack(">HHH", fid, len(payload), ftype)
    return head + bytes([checksum(head)]) + payload + bytes([checksum(payload)])


def parse(ftype: int, payload: bytes) -> dict | None:
    """One frame's payload -> {"heart_bpm": x} / {"breath_bpm": x} / {"distance_m": x} / {"present": 0|1}, or None."""
    if ftype in (BREATH, HEART) and len(payload) >= 4:
        v = struct.unpack("<f", payload[:4])[0]
        if v != v or v <= 0:                     # nan or 0: the module has no reading yet
            return None
        return {"heart_bpm" if ftype == HEART else "breath_bpm": round(float(v), 1)}
    if ftype == DISTANCE and len(payload) >= 8 and payload[0] != 0:
        v = struct.unpack("<f", payload[4:8])[0]
        return None if v != v else {"distance_m": round(float(v), 2)}
    if ftype == PRESENT and len(payload) >= 2:
        return {"present": 1 if struct.unpack("<H", payload[:2])[0] else 0}
    return None


class Framer:
    """Bytes in, (type, payload) frames out. Skips garbage until a frame with good checksums lines up."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buf += data
        out = []
        while True:
            i = self.buf.find(bytes([HEADER]))
            if i < 0:
                self.buf.clear()
                return out
            del self.buf[:i]
            if len(self.buf) < 8:
                return out
            head = bytes(self.buf[:7])
            fid, length, ftype = struct.unpack(">HHH", head[1:7])
            if self.buf[7] != checksum(head) or length > MAX_PAYLOAD or ftype not in KNOWN:
                del self.buf[:1]                 # not a real header: move on one byte
                continue
            if len(self.buf) < 8 + length + 1:
                return out
            payload = bytes(self.buf[8:8 + length])
            if self.buf[8 + length] == checksum(payload):
                out.append((ftype, payload))
                del self.buf[:8 + length + 1]
            else:
                del self.buf[:1]


def _open_serial(port: str, baud: int):
    import serial
    return serial.Serial(port, baud, timeout=0)


class Vitals:
    """One MR60BHA2. Opens lazily, reopens after errors, never raises. tick() returns a `body` object or None."""

    def __init__(self, cfg: dict, serial_factory=None, clock=time.monotonic):
        """cfg is the [vitals] table."""
        self.port = cfg["port"]
        self._baud = cfg["baud"]
        self._retry = cfg["retry_seconds"]
        self._silent = cfg["silent_seconds"]
        self._every = 1.0 / cfg["send_hz"]
        self._factory = serial_factory or _open_serial
        self._clock = clock
        self._framer = Framer()
        self._ser = None
        self._next_try = 0.0
        self._next_send = 0.0
        self._last_frame = None
        self._opened_at = 0.0
        self.latest = {}
        self.errors = 0
        self.last_error = ""

    def _fail(self, exc) -> None:
        self.errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"[:120]
        ser, self._ser = self._ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        self._next_try = self._clock() + self._retry

    def _poll(self) -> None:
        try:
            if self._ser is None:
                if self._clock() < self._next_try:
                    return
                self._ser = self._factory(self.port, self._baud)
                self._framer = Framer()
                self._opened_at = self._clock()
            for ftype, payload in self._framer.feed(self._ser.read(4096)):
                self._last_frame = self._clock()
                got = parse(ftype, payload)
                if got:
                    self.latest.update(got)
                    if got.get("present") == 0:              # nobody there: old rates no longer mean anything
                        self.latest.pop("heart_bpm", None)
                        self.latest.pop("breath_bpm", None)
            if self._clock() - max(self._opened_at, self._last_frame or 0.0) > self._silent:
                raise TimeoutError("silent")
        except Exception as exc:
            self._fail(exc)

    @property
    def online(self) -> bool:
        return self._last_frame is not None and self._clock() - self._last_frame <= self._silent

    def tick(self) -> dict | None:
        """At most send_hz times a second: {"heart_bpm"?, "breath_bpm"?, "distance_m"?} while online and reading."""
        self._poll()
        if not self.online or self._clock() < self._next_send:
            return None
        self._next_send = self._clock() + self._every
        body = {k: self.latest[k] for k in ("heart_bpm", "breath_bpm", "distance_m") if k in self.latest}
        return body if ("heart_bpm" in body or "breath_bpm" in body) else None

    def readings(self) -> dict:
        return {"vitals": self.online, "vitals_errors": self.errors, "vitals_error": self.last_error}

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
