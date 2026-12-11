"""Build the listening website from the real code: every cover and sound is made by player/cppn_engine.py,
the ninety days by site/days.py on the real state program and learner.

    python site/build.py               # everything, into _site/ (about 15 minutes on 2 cores)
    python site/build.py --quick       # atlas for the starting object only (about 5 minutes)

Needs ffmpeg on the PATH for the MP3s. Open _site/index.html through a web server (python -m http.server)."""
import argparse, json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "player")); sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
import common, cppn_engine as c

MUSIC = common.load_config("demo")["styles"]["mist"]["music"]
SR = 48000
OBJECTS = {}                                         # name -> object, shared with the worker processes


def mp3(path, x, kbps):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-b:a", f"{kbps}k", path], input=pcm, check=True)


def cases():
    """The gallery's sections: (section, file, P, A, D, object, heart, label)."""
    out = []
    for r, nm in enumerate(["pleasure", "arousal", "dominance"]):
        for v in [-.9, -.45, 0, .45, .9]:
            e = [0., 0., 0.]; e[r] = v
            out.append(("axis", f"axis_{nm}_{'m' if v < 0 else 'p'}{abs(v) * 100:03.0f}", *e, 1, None, f"{nm} {v:+.2f}"))
    for A in [.8, .4, 0, -.4, -.8]:
        for P in [-.8, -.4, 0, .4, .8]:
            out.append(("grid", f"grid_P{'m' if P < 0 else 'p'}{abs(P) * 10:02.0f}_A{'m' if A < 0 else 'p'}{abs(A) * 10:02.0f}", P, A, 0., 1, None, ""))
    for D in [-.8, 0, .8]:
        out.append(("dom", f"dom_D{'m' if D < 0 else 'p'}{abs(D) * 10:02.0f}", .4, .4, D, 1, None, f"D {D:+.1f}"))
    scenes = [("1 one person, quiet", 0.00, -0.47, -0.07, 62), ("2 talking fast, pacing", 0.06, 0.53, 0.12, 90),
              ("3 walks up, low steady voice", -0.01, -0.42, 0.42, 74), ("4 sits back, flat and low", -0.40, -0.77, -0.30, 60),
              ("5 two people, lively, warm", 0.52, 0.43, 0.09, 84)]
    out += [("scenes", f"scene{i + 1}", P, A, D, 1, hr, lab) for i, (lab, P, A, D, hr) in enumerate(scenes)]
    rng = np.random.default_rng(7)
    for k in range(40):
        e = tuple(np.round(rng.uniform(-.9, .9, 3), 2)); seed = int(rng.integers(1, 4))
        out.append(("random", f"random_{k + 1:02d}", *map(float, e), seed, None, f"object {seed}"))
    return out


def render_case(args):
    """One cover (JPEG) and its sound (MP3)."""
    out, name, e, obj, size, seconds, heart, kbps = args
    o = OBJECTS[obj] if isinstance(obj, str) else c.make_object(obj)
    Image.fromarray(c.picture(e, o, size)).save(f"{out}/{name}.jpg", quality=86)
    mp3(f"{out}/{name}.mp3", c.sound(e, o, MUSIC, seconds=seconds, heart_bpm=heart)[0], kbps)


ATLAS_P = [round(v, 2) for v in np.linspace(-.9, .9, 7)]; ATLAS_D = [round(v, 2) for v in np.linspace(-.8, .8, 5)]


def render_slice(args):
    """One atlas slice: a 7 x 7 sheet of covers and one MP3 of 49 six-second sounds, in reading order."""
    out, name, k = args
    o = OBJECTS[name]; sheet = Image.new("RGB", (1400, 1400)); pcm = []
    for j in range(7):
        for i in range(7):
            e = (ATLAS_P[i], ATLAS_P[j], ATLAS_D[k])
            sheet.paste(Image.fromarray(c.picture(e, o, 200)), (i * 200, (6 - j) * 200))
            pcm.append(c.sound(e, o, MUSIC, seconds=6.0)[0])
    sheet.save(f"{out}/{name}_d{k}.jpg", quality=84)
    mp3(f"{out}/{name}_d{k}.mp3", np.concatenate(pcm), 64)


def init(objects):
    OBJECTS.update(objects)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "_site"))
    ap.add_argument("--quick", action="store_true", help="atlas for the starting object only")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(); t0 = time.time()
    if not shutil.which("ffmpeg"):
        sys.exit("build: ffmpeg is needed for the MP3s (apt install ffmpeg / brew install ffmpeg)")
    media = os.path.join(a.out, "media"); atlas = os.path.join(media, "atlas2")
    os.makedirs(atlas, exist_ok=True)
    say = lambda m: print(f"[{time.time() - t0:5.0f} s] {m}", flush=True)

    say("ninety days in two rooms (real state program and learner)")
    import days
    sim = days.run(log=lambda m: None)
    objs = {"start": sim["home"]["snaps"][0], "home": sim["home"]["snaps"][90], "studio": sim["studio"]["snaps"][90]}
    for r in ("home", "studio"):
        for d in (0, 7, 30, 90):
            objs[f"{r}{d}"] = sim[r]["snaps"][d]
    for o in objs.values():
        o.pop("probe", None); o.pop("in_probe", None)

    jobs, data = [], []
    for sec, name, P, A, D, obj, heart, label in cases():
        jobs.append((media, name, (P, A, D), obj, 256, 8.0, heart, 112))
        data.append(dict(section=sec, file=name, P=P, A=A, D=D, object=obj, heart=heart, label=label))
    points = [("quiet, low", (0.0, -0.5, 0.0)), ("lively, warm", (0.5, 0.5, 0.0)), ("tense, leaning in", (-0.5, 0.5, 0.4))]
    for r in ("home", "studio"):
        for d in (0, 7, 30, 90):
            for i, (lab, e) in enumerate(points):
                name = f"days_{r}_d{d:02d}_p{i + 1}"
                jobs.append((media, name, e, f"{r}{d}", 256, 8.0, None, 112))
                data.append(dict(section="days", file=name, P=e[0], A=e[1], D=e[2], object=1, heart=None,
                                 label=f"{r}, day {d}: {lab}", room=r, day=d, point=lab))
    slices = [(atlas, n, k) for n in (["start"] if a.quick else ["start", "home", "studio"]) for k in range(5)]
    with Pool(a.workers, initializer=init, initargs=(objs,)) as pool:
        say(f"{len(jobs)} gallery covers and sounds")
        pool.map(render_case, jobs, chunksize=4)
        say(f"{len(slices)} atlas slices of 49 points each")
        pool.map(render_slice, slices)

    curve = {r: [round(row["cos"], 3) for row in sim[r]["log"]] for r in sim}
    page = open(os.path.join(HERE, "page", "index.html"), encoding="utf-8").read()
    page = page.replace("__DATA__", json.dumps(data)).replace("__CURVE__", json.dumps(curve))
    if a.quick:                                       # only the starting object has an atlas
        page = page.replace('<button data-o="home" aria-pressed="false">Home, day 90</button><button data-o="studio" aria-pressed="false">Studio, day 90</button>', "")
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write(page)
    say(f"done: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
