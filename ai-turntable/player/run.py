"""run: starts every program as a child process, restarts the ones that exit, stops them all on exit."""

import argparse
import signal
import subprocess
import sys
import time

import common


def commands(mode: str | None) -> dict[str, list[str]]:
    """Command line for each program in [run] programs, plus the debug page if enabled."""
    run = common.load_config(mode)["run"]
    names = list(run["programs"]) + (["debug"] if run["debug_page"] else [])
    extra = ["--mode", mode] if mode else []
    return {name: [sys.executable, f"{name}.py", *extra] for name in names}


def stop(p: subprocess.Popen) -> None:
    """Stop a child. On Windows a venv's python.exe starts the real interpreter as its own
    child, so the whole tree must go."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        p.terminate()


def stop_all(children: dict[str, subprocess.Popen]) -> None:
    for p in children.values():
        if p.poll() is None:
            stop(p)
    deadline = time.monotonic() + 3.0
    for p in children.values():
        try:
            p.wait(max(deadline - time.monotonic(), 0.0))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="start every program")
    parser.add_argument("--mode", choices=common.MODES, help="defaults to `mode` in config.toml")
    mode = parser.parse_args().mode
    run = common.load_config(mode)["run"]
    cmds = commands(mode)
    children: dict[str, subprocess.Popen] = {}
    restart_at: dict[str, float] = {}     # name -> monotonic time to start it next
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"run: starting {', '.join(cmds)}", flush=True)
    try:
        while True:
            now = time.monotonic()
            for name, cmd in cmds.items():
                p = children.get(name)
                if p is not None and p.poll() is not None:
                    del children[name]
                    if run["restart"] and (p.returncode != 0 or run["restart_clean"]):
                        print(f"run: {name} exited (code {p.returncode}), "
                              f"restarting in {run['restart_delay']} s", flush=True)
                        restart_at[name] = now + run["restart_delay"]
                    else:
                        print(f"run: {name} exited (code {p.returncode})", flush=True)
                        restart_at[name] = float("inf")
                elif p is None and now >= restart_at.get(name, 0.0):
                    children[name] = subprocess.Popen(cmd, cwd=common.ROOT)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        stop_all(children)
        print("run: stopped", flush=True)


if __name__ == "__main__":
    main()
