"""radar: read Hi-Link LD2450 / LD2410C 24 GHz radar modules over a serial port.

Both modules stream binary frames by themselves after power-up (256000 baud, 8N1, little-endian).
Library use: Port(...).poll(). Bench use: `uv run python radar.py --list` and `--port COM7 --kind ld2450`.
"""

import argparse
import struct
import sys
import time

import common

KINDS = ("ld2450", "ld2410c")

LD2450_HEAD = b"\xAA\xFF\x03\x00"
LD2450_TAIL = b"\x55\xCC"
LD2450_SIZE = 30

LD2410C_HEAD = b"\xF4\xF3\xF2\xF1"
LD2410C_TAIL = b"\xF8\xF7\xF6\xF5"
LD2410C_MAX_LEN = 64          # a basic frame is 13, engineering mode 35; anything bigger is noise
LD2410C_MIN_LEN = 13          # type, head, the basic fields, tail, check


def _signed(raw: int) -> int:
    """LD2450 sign rule: bit 15 set means positive (raw - 32768), otherwise negative (-raw)."""
    return raw - 32768 if raw & 0x8000 else -raw


def parse_ld2450(frame: bytes) -> list[dict]:
    """Decode one LD2450 frame into its targets. Empty slots are dropped; a bad frame gives []."""
    if len(frame) != LD2450_SIZE or not frame.startswith(LD2450_HEAD) or not frame.endswith(LD2450_TAIL):
        return []
    targets = []
    for i in range(3):
        chunk = frame[4 + 8 * i: 12 + 8 * i]
        if not any(chunk):
            continue
        x, y, speed, res = struct.unpack("<HHHH", chunk)
        targets.append({"x": _signed(x), "y": _signed(y), "speed": _signed(speed), "res": res})
    return targets


def parse_ld2410c(frame: bytes) -> dict | None:
    """Decode the basic fields of an LD2410C report frame (also the front of an engineering one)."""
    if len(frame) < 10 + LD2410C_MIN_LEN or not frame.startswith(LD2410C_HEAD) or not frame.endswith(LD2410C_TAIL):
        return None
    length = struct.unpack_from("<H", frame, 4)[0]
    if length != len(frame) - 10 or length < LD2410C_MIN_LEN:
        return None
    body = frame[6:6 + length]
    if body[0] not in (0x01, 0x02) or body[1] != 0xAA:
        return None
    state, move_cm, move_energy, still_cm, still_energy, detect_cm = struct.unpack_from("<BHBHBH", body, 2)
    return {"state": state, "move_cm": move_cm, "move_energy": move_energy,
            "still_cm": still_cm, "still_energy": still_energy, "detect_cm": detect_cm}


class Framer:
    """Cuts a byte stream into complete frames of one kind. Survives garbage, partial frames, chunks split anywhere."""

    def __init__(self, kind: str):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.kind = kind
        self._head = LD2450_HEAD if kind == "ld2450" else LD2410C_HEAD
        self._buf = bytearray()
        self.discarded = 0       # bytes thrown away while looking for a frame

    def _drop(self, n: int) -> None:
        del self._buf[:n]
        self.discarded += n

    def _frame_size(self) -> int | None:
        """Size of the frame at the start of the buffer: 0 if it cannot be one, None if not known yet."""
        buf = self._buf
        if self.kind == "ld2450":
            return LD2450_SIZE
        if len(buf) < 6:
            return None
        length = struct.unpack_from("<H", buf, 4)[0]
        if not LD2410C_MIN_LEN <= length <= LD2410C_MAX_LEN:
            return 0
        return length + 10

    def _tail_ok(self, size: int) -> bool:
        # A mid-stream join on an LD2450 frame whose target bytes hold AA FF 03 00 and 55 CC could
        # mis-sync, but that needs coordinates beyond the module's 6 m range.
        tail = LD2450_TAIL if self.kind == "ld2450" else LD2410C_TAIL
        return bytes(self._buf[size - len(tail):size]) == tail

    def feed(self, data: bytes) -> list[bytes]:
        """Add bytes; return the complete frames now available, oldest first."""
        self._buf += data
        frames = []
        while True:
            i = self._buf.find(self._head)
            if i < 0:                                  # keep only a possible start of a header
                self._drop(max(0, len(self._buf) - (len(self._head) - 1)))
                break
            if i:
                self._drop(i)
            size = self._frame_size()
            if size is None or (size and len(self._buf) < size):
                break                                  # wait for more bytes
            if size == 0 or not self._tail_ok(size):
                self._drop(1)                          # false header: resync one byte on
                continue
            frames.append(bytes(self._buf[:size]))
            del self._buf[:size]
        return frames


def _open_serial(port: str, baud: int):
    """Open a pyserial port in non-blocking mode. Imported here so the module works without pyserial."""
    import serial
    return serial.Serial(port, baud, timeout=0)


class Port:
    """One radar on one serial port. Opens lazily, reopens after errors, never raises."""

    def __init__(self, port: str, kind: str, cfg: dict, serial_factory=None):
        self.port = port
        self.kind = kind
        self._baud = cfg["baud"]
        self._retry = cfg["retry_seconds"]
        self._silent = cfg["silent_seconds"]
        self._factory = serial_factory or _open_serial
        self._framer = Framer(kind)
        self._parse = parse_ld2450 if kind == "ld2450" else parse_ld2410c
        self._ser = None
        self._next_try = 0.0
        self._opened_at = 0.0
        self._last_frame = None
        self.errors = 0
        self.last_error = ""

    def _fail(self, exc: BaseException) -> None:
        self.errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"
        self._close_quietly()
        self._next_try = time.monotonic() + self._retry

    def _close_quietly(self) -> None:
        ser, self._ser = self._ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def poll(self) -> list:
        """Everything parsed since the last call. [] when nothing arrived or the port is absent."""
        try:
            if self._ser is None:
                if time.monotonic() < self._next_try:
                    return []
                self._ser = self._factory(self.port, self._baud)
                self._framer = Framer(self.kind)       # drop half a frame left over from before
                self._opened_at = time.monotonic()
            out = []
            for frame in self._framer.feed(self._ser.read(4096)):
                self._last_frame = time.monotonic()
                parsed = self._parse(frame)
                if self.kind == "ld2450" or parsed is not None:
                    out.append(parsed)
            last = max(self._opened_at, self._last_frame or 0.0)
            if time.monotonic() - last > self._silent:   # open but mute: reopen it
                raise TimeoutError("silent")
            return out
        except Exception as exc:                       # includes ImportError and SerialException
            self._fail(exc)
            return []

    @property
    def online(self) -> bool:
        """A complete frame arrived within silent_seconds."""
        return self._last_frame is not None and time.monotonic() - self._last_frame <= self._silent

    def close(self) -> None:
        self._close_quietly()


# ---------------------------------------------------------------- command line

def _hex(data: bytes) -> str:
    return " ".join(f"{b:02X}" for b in data)


def _describe(kind: str, frame: bytes) -> str:
    if kind == "ld2450":
        targets = parse_ld2450(frame)
        if not targets:
            return "no target"
        return "; ".join(f"x={t['x']} mm, y={t['y']} mm, speed={t['speed']} cm/s, res={t['res']} mm" for t in targets)
    r = parse_ld2410c(frame)
    if r is None:
        return "not a valid report frame"
    names = {0: "none", 1: "moving", 2: "stationary", 3: "moving+stationary"}
    return (f"state={names.get(r['state'], r['state'])}, moving {r['move_cm']} cm (energy {r['move_energy']}), "
            f"stationary {r['still_cm']} cm (energy {r['still_energy']}), detect {r['detect_cm']} cm")


def list_ports() -> int:
    try:
        from serial.tools import list_ports
    except ImportError:
        print("pyserial is not installed. Run: uv add pyserial")
        return 1
    ports = sorted(list_ports.comports(), key=lambda p: p.device)
    if not ports:
        print("No serial ports found. Plug in the USB-serial adapter and run this again.")
        return 0
    for p in ports:
        vidpid = f"{p.vid:04X}:{p.pid:04X}" if p.vid is not None and p.pid is not None else "-"
        print(f"{p.device}: {p.description or '-'} | VID:PID {vidpid} | serial {p.serial_number or '-'} | "
              f"location {p.location or '-'}")
    return 0


def listen(args) -> int:
    baud = args.baud
    if not baud:
        try:
            baud = common.load_config()["radar"]["baud"]
        except Exception as exc:
            baud = 256000
            print(f"Could not read the baud from config.toml ({type(exc).__name__}: {exc}); using {baud}.")
    try:
        ser = _open_serial(args.port, baud)
    except Exception as exc:
        print(f"Cannot open {args.port}: {type(exc).__name__}: {exc}")
        return 1
    framer = Framer(args.kind)
    total = frames = shown = 0
    read_failed = False
    first = seen = b""
    start = time.monotonic()
    print(f"Listening on {args.port} at {baud} baud as {args.kind} for {args.seconds:g} s. Ctrl+C stops early.")
    try:
        while time.monotonic() - start < args.seconds:
            try:
                data = ser.read(4096)
            except Exception as exc:
                print(f"Read failed: {type(exc).__name__}: {exc}")
                read_failed = True
                break
            if not data:
                time.sleep(0.01)
                continue
            total += len(data)
            seen = (seen + data)[-4096:]
            if len(first) < 64:
                first += data[:64 - len(first)]
            for frame in framer.feed(data):
                frames += 1
                if shown < args.max_lines:
                    shown += 1
                    line = f"{time.monotonic() - start:6.2f} s  {_hex(frame)}"
                    if not args.raw_only:
                        line += f"  ->  {_describe(args.kind, frame)}"
                    print(line)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass
    elapsed = max(time.monotonic() - start, 1e-9)
    if frames > shown:
        print(f"({frames - shown} more frames not printed, see --max-lines)")
    print(f"\nSummary: {total} bytes received, {frames} frames decoded ({frames / elapsed:.1f} per second), "
          f"{framer.discarded} bytes discarded while resyncing.")
    if total and not frames:
        print(f"First {len(first)} raw bytes: {_hex(first)}")
        other = "ld2410c" if args.kind == "ld2450" else "ld2450"
        if (LD2450_HEAD if other == "ld2450" else LD2410C_HEAD) in seen:
            print(f"This looks like an {other}; rerun with --kind {other}.")
        print("Bytes arrived but no frame matched. Check: --kind (ld2450 vs ld2410c), the baud rate, "
              "and whether TX and RX are swapped. Any of these gives garbage.")
    elif not total and not read_failed:
        print("No bytes at all. Check: the radar has power (5 V), and its TX pin goes to the adapter's RX pin.")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="radar: bench diagnostic for LD2450 / LD2410C")
    p.add_argument("--list", action="store_true", help="list serial ports and exit")
    p.add_argument("--port", help="serial port, for example COM7 or /dev/ttyUSB0")
    p.add_argument("--kind", choices=KINDS, help="which radar is on that port")
    p.add_argument("--baud", type=int, help="override [radar] baud from config.toml")
    p.add_argument("--seconds", type=float, default=10.0, help="how long to listen (default 10)")
    p.add_argument("--raw-only", action="store_true", help="print raw frames without decoding them")
    p.add_argument("--max-lines", type=int, default=40, help="print at most this many frames (default 40)")
    args = p.parse_args()
    if args.list:
        sys.exit(list_ports())
    if not args.port or not args.kind:
        p.error("give --port and --kind, or --list to see the ports")
    sys.exit(listen(args))


if __name__ == "__main__":
    main()
