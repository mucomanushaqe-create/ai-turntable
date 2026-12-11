"""light: shows LightEngine on the screen. Listens to `state` and to the music's `layers`."""

import sys
import time

import pygame

import common
from light_engine import LightEngine


def main() -> None:
    cfg = common.load_config(common.parse_mode("light: engine -> screen"))
    s = cfg["screen"]
    try:
        bus = common.Bus(cfg, "light")
    except OSError:
        print(f"light: port {cfg['net']['light']} is taken, is it already running?", flush=True)
        sys.exit(1)
    try:
        pygame.display.init()      # only the display: no audio device may be opened here
        # render_scale < 1: draw a smaller picture and let the display enlarge it (the Pi's CPU
        # cannot fill the whole screen 30 times a second). The circle is still given in screen pixels.
        scale = float(s["render_scale"])
        flags = (pygame.FULLSCREEN if s["fullscreen"] else 0) | (pygame.SCALED if scale != 1 else 0)
        screen = pygame.display.set_mode((round(s["width"] * scale), round(s["height"] * scale)), flags)
        pygame.display.set_caption("light")
        if s["fullscreen"]:
            pygame.mouse.set_visible(False)
    except pygame.error as e:
        print(f"light: cannot open a window ({e})", flush=True)
        bus.close()
        sys.exit(1)

    # The picture reaches circle_bleed px past the hole's rim; blit clips what falls off the screen.
    bleed_px = max(s["circle_bleed"], 0)
    r = round((s["circle_r"] + bleed_px) * scale)
    at = (round(s["circle_x"] * scale) - r, round(s["circle_y"] * scale) - r)
    engine = LightEngine(cfg, 2 * r, bleed=bleed_px / s["circle_r"])
    failures = common.Failures("light")
    clock = pygame.time.Clock()
    state = {"awake_level": 0.0}       # black until the first `state` arrives
    layers = None
    layers_at = float("-inf")
    timeout = float(s["layers_timeout"])
    fps = 0.0
    frames, window_start = 0, time.monotonic()
    last = window_start
    print(f"light: running ({cfg['mode']}), {s['width']}x{s['height']} drawn at x{scale:g}, drawn circle r={r}, "
          f"cap {s['fps']} fps", flush=True)
    try:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
            for msg in bus.recv():
                if msg["type"] == "state":
                    state = {k: v for k, v in msg.items() if k not in ("type", "t")}
                elif msg["type"] == "layers":
                    layers = {k: v for k, v in msg.items() if k not in ("type", "t")}
                    layers_at = time.monotonic()

            now = time.monotonic()
            dt, last = now - last, now
            screen.fill((0, 0, 0))
            try:
                frame = engine.render(dt, state, layers if now - layers_at <= timeout else None)
                screen.blit(pygame.image.frombuffer(frame.tobytes(), (2 * r, 2 * r), "RGB"), at)
            except Exception:
                failures.note()         # an odd frame stays black
                failures.report()
            pygame.display.flip()

            frames += 1
            if now - window_start >= 1.0:
                fps = frames / (now - window_start)
                frames, window_start = 0, now
            bus.alive(fps=round(fps, 1), errors=failures.count)
            clock.tick(s["fps"])
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()
        bus.close()


if __name__ == "__main__":
    main()
