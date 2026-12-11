"""arm: lowers the tonearm when `awake` goes 0->1 and raises it when 1->0. Tonight: log only."""

import sys
import time

import common


def main() -> None:
    cfg = common.load_config(common.parse_mode("arm: tonearm"))
    a = cfg["arm"]
    try:
        bus = common.Bus(cfg, "arm")
    except OSError:
        print(f"arm: port {cfg['net']['arm']} is taken, is it already running?", flush=True)
        sys.exit(1)
    steps = round(a["travel_deg"] / 360 * a["steps_per_rev"])
    if a["backend"] != "log":
        print(f"arm: backend {a['backend']!r} is not implemented, behaving as 'log'", flush=True)
    print(f"arm: running, travel {steps} steps", flush=True)
    awake = None   # unknown until the first state: it is where the arm already is
    try:
        while True:
            for msg in bus.recv():
                if msg["type"] != "state" or msg.get("awake") not in (0, 1):
                    continue
                if awake is None:
                    awake = msg["awake"]
                    print(f"arm: first state, taking the arm as {'down' if awake else 'up'}", flush=True)
                elif msg["awake"] != awake:
                    awake = msg["awake"]
                    verb = "lower" if awake else "raise"
                    print(f"arm: would {verb}: {'+' if awake else '-'}{steps} steps, "
                          f"{steps * a['step_delay']:.1f} s", flush=True)
            bus.alive(awake=awake)
            time.sleep(cfg["net"]["poll_seconds"])
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()


if __name__ == "__main__":
    main()
