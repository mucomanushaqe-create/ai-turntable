"""debug: the debug page. Serves debug.html, shows live state, forwards sliders and buttons."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import common

MAX_BODY = 4096
latest = {"state": None, "layers": None}   # newest messages
seen = {}                                  # program name -> time.monotonic() of last alive
readings = {}                              # program name -> the other fields of its last alive
lock = threading.Lock()


def status() -> dict:
    now = time.monotonic()
    with lock:
        return {"state": latest["state"], "layers": latest["layers"],
                "alive": {name: round(now - t, 2) for name, t in seen.items()},
                "readings": dict(readings)}


def make_handler(cfg: dict, sender: common.Bus):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                page = (common.ROOT / "debug.html").read_text(encoding="utf-8")
                page = page.replace("__REFRESH_MS__", str(cfg["debug"]["refresh_ms"]))
                page = page.replace("__ALIVE_TIMEOUT__", str(cfg["debug"]["alive_timeout"]))
                self._reply(200, page.encode(), "text/html; charset=utf-8")
            elif self.path == "/status":
                self._reply(200, json.dumps(status()).encode(), "application/json")
            else:
                self._reply(404, b"not found", "text/plain")

        def do_POST(self):
            routes = {"/set": ("state", "set"), "/sim": ("sense", "sim")}
            if self.path not in routes:
                return self._reply(404, b"not found", "text/plain")
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(length, MAX_BODY)))
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._reply(400, b"need a JSON object", "text/plain")
            target, kind = routes[self.path]
            sender.send(target, {**body, "type": kind})
            self._reply(200, b"{}", "application/json")

        def log_message(self, *args):   # keep the console quiet
            pass

    return Handler


def main() -> None:
    cfg = common.load_config(common.parse_mode("debug: the debug page"))
    try:
        bus = common.Bus(cfg, "debug")
    except OSError:
        print(f"debug: port {cfg['net']['debug']} is taken, is it already running?", flush=True)
        sys.exit(1)
    try:
        server = ThreadingHTTPServer((cfg["net"]["host"], cfg["net"]["debug_http"]),
                                     make_handler(cfg, common.Bus(cfg)))
    except OSError:
        print(f"debug: port {cfg['net']['debug_http']} is taken, is it already running?", flush=True)
        sys.exit(1)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"debug: http://{cfg['net']['host']}:{cfg['net']['debug_http']}", flush=True)
    try:
        while True:
            for msg in bus.recv():
                with lock:
                    kind = msg["type"]
                    if kind in ("state", "layers"):
                        latest[kind] = msg
                    elif kind == "alive" and isinstance(msg.get("name"), str):
                        seen[msg["name"]] = time.monotonic()
                        readings[msg["name"]] = {k: v for k, v in msg.items()
                                                 if k not in ("type", "t", "name")}
            bus.alive()
            time.sleep(cfg["net"]["poll_seconds"])
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        bus.close()


if __name__ == "__main__":
    main()
