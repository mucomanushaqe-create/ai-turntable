"""Acceptance for the three real-time criteria: startup, state rate, isolation.

    uv run python tests/live_check.py --seconds 600

Runs for real: the sound card plays (volume held at 0.03) and the light window opens.
Writes out/accept/live.json, prints a short table, exits 0 only if everything passed.
"""

import argparse
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import run  # noqa: E402

MODE = "demo"
VOLUME = 0.03
SETTLE = 10        # seconds after play before the strict checks start (the needle ramp is 6 s)
FIVE = ["sense", "state", "music", "light", "arm"]
CFG = common.load_config(MODE)
BASE = f"http://{CFG['net']['host']}:{CFG['net']['debug_http']}"
FRESH = CFG["debug"]["alive_timeout"]


# ---- talking to the debug page ------------------------------------------------

def status() -> dict | None:
    try:
        with urllib.request.urlopen(BASE + "/status", timeout=2) as r:
            return json.load(r)
    except Exception:
        return None


def post(path: str, body: dict) -> None:
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=2).close()
    except Exception:
        pass


def missing(st: dict | None, names=FIVE) -> list[str]:
    """Programs without a fresh alive."""
    if st is None:
        return list(names)
    return [n for n in names if st["alive"].get(n, 1e9) > FRESH]


def wait_alive(limit: float) -> float | None:
    """Seconds until all five are alive, or None."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        if not missing(status()):
            return time.monotonic() - t0
        time.sleep(0.25)
    return None


def unhealthy(st: dict | None, names=("music", "light")) -> list[str]:
    """What is wrong with a playing system, beyond being alive: the music must be on the real
    card, nothing may be throwing, and the layers must be moving. Silent mode and a throwing
    engine both keep counting blocks and frames, so counting alone proves nothing."""
    if st is None:
        return ["no status"]
    rd, out = st.get("readings", {}), []
    if "music" in names:
        m = rd.get("music", {})
        if m.get("audio") != "device":
            out.append(f"music audio is {m.get('audio')!r}")
    for n in names:
        if rd.get(n, {}).get("errors") != 0:
            out.append(f"{n} errors = {rd.get(n, {}).get('errors')!r}")
    if "music" in names:
        lv = (st.get("layers") or {}).get("levels")
        if not lv or not any(v > 0 for v in lv):
            out.append("layers.levels are all zero")
    return out


def start_playing() -> bool:
    """Volume first, always the quiet one, then the play key. Each step is confirmed on
    /status, because a message sent to a program that is not listening yet is lost."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < 15:
        st = status()
        if st and st["state"] and abs(st["state"]["volume"] - VOLUME) < 1e-6:
            break
        post("/set", {"volume": VOLUME})
        time.sleep(0.3)
    else:
        return False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 15:
        st = status()
        if st and st["state"] and st["state"]["awake"] == 1:
            return True
        post("/sim", {"play": 1})      # toggles, so only while awake is still 0
        time.sleep(0.6)
    return False


def keep_quiet(st: dict | None) -> None:
    """If state was restarted it forgot the volume. Never let it stay loud."""
    if st and st["state"] and st["state"]["volume"] > VOLUME + 0.01:
        post("/set", {"volume": VOLUME})


# ---- processes ------------------------------------------------------------------

def ports_free() -> list[str]:
    taken = []
    net = CFG["net"]
    for name in FIVE + ["debug"]:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind((net["host"], net[name]))
        except OSError:
            taken.append(f"udp {name}")
        finally:
            s.close()
    s = socket.socket()
    try:
        s.bind((net["host"], net["debug_http"]))
    except OSError:
        taken.append("tcp debug_http")
    finally:
        s.close()
    return taken


def stop(p: subprocess.Popen | None) -> None:
    if p is not None and p.poll() is None:
        run.stop(p)
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()


# ---- phases -----------------------------------------------------------------------

def phase_startup(seconds: int) -> tuple[dict, dict]:
    """run.py --mode demo; every second all five alive, run.py never reports an exit."""
    lines: list[str] = []
    p = subprocess.Popen([sys.executable, "run.py", "--mode", MODE], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace")
    threading.Thread(target=lambda: [lines.append(l.rstrip()) for l in p.stdout], daemon=True).start()
    res = {"seconds": seconds, "polls": 0, "polls_all_alive": 0, "first_missing": None,
           "run_exits": [], "problems": [], "passed": False}
    rate = {"passed": False}
    try:
        up = wait_alive(40)
        res["seconds_to_all_alive"] = None if up is None else round(up, 1)
        if up is None:
            res["error"] = f"not all alive after 40 s: {missing(status())}"
            return res, rate
        playing = start_playing()
        res["playing"] = playing
        seqs, fps, blocks = [], [], []
        t_play = time.monotonic()
        t_end = t_play + seconds
        nxt = time.monotonic()
        while time.monotonic() < t_end:
            st = status()
            res["polls"] += 1
            gone = missing(st)
            if not gone:
                res["polls_all_alive"] += 1
            elif res["first_missing"] is None:
                res["first_missing"] = {"poll": res["polls"], "programs": gone}
            keep_quiet(st)
            if time.monotonic() - t_play > SETTLE:        # the needle ramp is done
                bad = unhealthy(st)
                if bad:
                    res["problems"].append({"poll": res["polls"], "what": bad})
            if st and st["state"]:
                seqs.append((time.monotonic(), st["state"]["seq"]))
            rd = (st or {}).get("readings", {})
            if "light" in rd:
                fps.append(rd["light"].get("fps", 0))
            if "music" in rd:
                blocks.append((rd["music"].get("blocks", 0), rd["music"].get("underruns", 0),
                               rd["music"].get("audio")))
            nxt += 1.0
            time.sleep(max(nxt - time.monotonic(), 0.0))
        res["run_exits"] = [l for l in lines if "exited" in l]
        if p.poll() is not None:
            res["run_exits"].append(f"run.py itself ended (code {p.returncode})")
        res["passed"] = bool(playing) and res["polls"] > 0 and res["polls_all_alive"] == res["polls"] \
            and not res["run_exits"] and not res["problems"]
        fps = [f for f in fps if f]
        if fps:
            res["light_fps_min"], res["light_fps_mean"] = round(min(fps), 1), round(sum(fps) / len(fps), 1)
        if blocks:
            res["music_underruns"], res["music_audio"] = blocks[-1][1], sorted({b[2] for b in blocks if b[2]})
        if len(seqs) > 1 and seqs[-1][0] > seqs[0][0]:
            r = (seqs[-1][1] - seqs[0][1]) / (seqs[-1][0] - seqs[0][0])
            want = CFG["state"]["rate_hz"]
            rate = {"measured_hz": round(r, 2), "expected_hz": want, "seq_first": seqs[0][1],
                    "seq_last": seqs[-1][1], "passed": abs(r - want) <= 0.1 * want}
        return res, rate
    finally:
        res["run_log_tail"] = lines[-8:]
        stop(p)


def watch(seconds: int, names: tuple) -> list[dict]:
    """One /status sample a second."""
    out, nxt = [], time.monotonic()
    for _ in range(seconds):
        nxt += 1.0
        time.sleep(max(nxt - time.monotonic(), 0.0))
        st = status()
        keep_quiet(st)
        rd = (st or {}).get("readings", {})
        out.append({"problems": unhealthy(st, names), "seq": (st or {}).get("state", {}) and st["state"]["seq"],
                    "blocks": rd.get("music", {}).get("blocks"),
                    "fps": rd.get("light", {}).get("fps"),
                    "light_age": (st or {}).get("alive", {}).get("light"),
                    "layers_age": None if not st or not st["layers"] else round(time.time() - st["layers"]["t"], 2)})
    return out


def rising(values: list) -> bool:
    """Keeps advancing. Readings that come through `alive` are up to a second old, so two
    samples one second apart can show the same number: look at samples two apart."""
    if len(values) < 3 or not all(isinstance(v, (int, float)) for v in values):
        return False
    return all(c > a for a, c in zip(values, values[2:]))


def phase_isolation() -> dict:
    """Programs started one by one, nothing restarts them. Kill sense, then light."""
    procs: dict[str, subprocess.Popen] = {}
    res = {"passed": False}
    try:
        for name, cmd in run.commands(MODE).items():
            procs[name] = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if wait_alive(40) is None:
            res["error"] = f"not all alive after 40 s: {missing(status())}"
            return res
        res["playing"] = start_playing()
        time.sleep(SETTLE)                             # let the light and the ramp settle
        stop(procs["sense"])
        s = watch(10, ("music", "light"))
        res["after_sense_killed"] = {
            "state_seq": [x["seq"] for x in s], "music_blocks": [x["blocks"] for x in s],
            "layers_age_max": max((x["layers_age"] for x in s if x["layers_age"] is not None), default=None),
            "light_fps": [x["fps"] for x in s], "problems": [x["problems"] for x in s if x["problems"]]}
        a = res["after_sense_killed"]
        a["passed"] = (not a["problems"] and rising(a["state_seq"]) and rising(a["music_blocks"])
                       and all(x["layers_age"] is not None and x["layers_age"] < 1.0 for x in s)
                       and all((x["light_age"] or 1e9) <= FRESH and (x["fps"] or 0) > 0 for x in s))
        stop(procs["light"])
        s = watch(10, ("music",))
        res["after_light_killed"] = {"music_blocks": [x["blocks"] for x in s],
                                     "state_seq": [x["seq"] for x in s],
                                     "problems": [x["problems"] for x in s if x["problems"]]}
        b = res["after_light_killed"]
        b["passed"] = not b["problems"] and rising(b["music_blocks"])
        res["passed"] = bool(res["playing"]) and a["passed"] and b["passed"]
        return res
    finally:
        for p in procs.values():
            stop(p)


def main() -> None:
    parser = argparse.ArgumentParser(description="acceptance: startup, state rate, isolation")
    parser.add_argument("--seconds", type=int, default=600, help="length of the startup run")
    seconds = parser.parse_args().seconds
    busy = ports_free()
    if busy:
        print(f"live_check: ports already taken ({', '.join(busy)}); is something running?", flush=True)
        sys.exit(2)
    out = {"mode": MODE, "volume": VOLUME, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        print(f"live_check: startup + state rate, {seconds} s ...", flush=True)
        out["startup"], out["state_rate"] = phase_startup(seconds)
        time.sleep(1)
        print("live_check: isolation, about 40 s ...", flush=True)
        out["isolation"] = phase_isolation()
    finally:
        time.sleep(1)
        out["ports_free_at_end"] = not ports_free()
    out["passed"] = (out["startup"]["passed"] and out["state_rate"]["passed"]
                     and out["isolation"]["passed"] and out["ports_free_at_end"])
    dest = ROOT / "out" / "accept" / "live.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")

    su, sr, iso = out["startup"], out["state_rate"], out["isolation"]
    ok = lambda b: "PASS" if b else "FAIL"
    print()
    print(f"startup     {ok(su['passed'])}  {su['polls_all_alive']}/{su['polls']} polls with all five alive, "
          f"run.py exits: {len(su['run_exits'])}, problems: {len(su['problems'])}, first all-alive after {su.get('seconds_to_all_alive')} s")
    print(f"state rate  {ok(sr['passed'])}  {sr.get('measured_hz')} Hz (want {sr.get('expected_hz')} +-10%)")
    a, b = iso.get("after_sense_killed", {}), iso.get("after_light_killed", {})
    print(f"isolation   {ok(iso['passed'])}  sense killed: {ok(a.get('passed'))}, light killed: {ok(b.get('passed'))}")
    print(f"ports free at end: {out['ports_free_at_end']}   ->  {dest}")
    print(f"overall     {ok(out['passed'])}")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
