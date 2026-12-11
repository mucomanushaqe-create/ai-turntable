# AI turntable

The turntable senses how a room feels and answers with a round picture and its sound, like a record.
The room is read as three numbers, measured from its usual self: pleasure, arousal and dominance (each −1 to +1).
One small pattern network (a CPPN) turns those numbers into the cover;
read around four circles, the same network gives the sound. The object learns its room by itself.

| Folder | What it is |
|---|---|
| `player/` | Everything that runs on the device: sensing (`sense.py`, `voice.py`, `vitals.py`), the three numbers (`state.py`), the engine (`cppn_engine.py`), the learner (`learning.py`) and the live program (`record.py`), plus the team's music, light and arm programs |
| `site/` | Builds the listening website from the same code: `build.py`, the two-room simulation `days.py`, the page template |
| `pi/` | Raspberry Pi setup and service files |
| `docs/` | The class presentation (`turntable_slides.pdf`) |

## Slides

The class presentation is `docs/turntable_slides.pdf` (21 slides). It opens directly; nothing needs to run.

## The website

On GitHub it builds itself. The workflow (`.github/workflows/site.yml`) runs `site/build.py` on every push to
`main` (about 15 minutes) and publishes the page.

1. **Settings → Pages → Source**: choose **GitHub Actions**. Then push, or run it by hand: **Actions → website → Run workflow**.
2. The site appears at `https://<user>.github.io/<repo>/`. To show the link on the repo page, click the gear next to
   **About** and tick **Use your GitHub Pages website**.
3. To take it down: **Settings → Pages → ⋯ → Unpublish site**. To stop it rebuilding: **Actions → website → ⋯ →
   Disable workflow** (enable it again the same way).

GitHub Pages on a private repo needs a paid plan; on a free account the repo must be public.

On your own computer (Python 3.11+ and ffmpeg, e.g. `brew install ffmpeg`):

```
unzip ai-turntable.zip && cd ai-turntable
pip install -r site/requirements.txt
python site/build.py            # or --quick: atlas for the starting object only (about 4 minutes)
python -m http.server -d _site  # then open http://localhost:8000
```

Every cover and sound on the page is made by `player/cppn_engine.py`; the ninety days run the real
`state.py` and `learning.py` in two invented rooms (only the rooms are invented, see `site/days.py`).

## On the device: the same code with the real room

`record.py` is the live side of the simulation. It listens to the state program, and every minute someone is
there it runs the same `learning.Watcher` and `Learner` as `site/days.py`, draws the cover on the screen and
plays its sound. What it learns is kept in `player/out/record_object.pkl`, so it remembers its room across
restarts; each minute's numbers go to `player/out/albums/`, one file a day.

On the turntable (Raspberry Pi):

1. Copy the `player` folder to the Pi, as the team usually deploys (see `pi/README.md`).
2. In `player/config.toml`, under `[pi.run]`: `programs = ["sense", "state", "record", "arm", "voice"]`
   (`"record"` replaces `"music"` and `"light"`).
3. Restart: `sudo systemctl restart turntable`, and watch it with `journalctl -u turntable -f`.

On a laptop: put `"record"` in place of `"music", "light"` in `[run] programs`, then `cd player && uv run python run.py`.

Settings are in `[record]` in `config.toml`: `cover_px` (computed size; the Pi uses 96), `clip_seconds`, `sound`.

| Simulation (`site/days.py`) | Device (`record.py`) |
|---|---|
| Invented room reacts to what is shown | The real room, through the real sensors |
| Readings: the room's numbers plus noise | Readings: the state program's numbers (tone, energy, dominance) |
| Someone leaves: the simulation decides | Someone leaves: presence drops |
| 90 days in about a minute | Real time; the nightly step runs at local midnight |

Not yet done on the device: the heart and breathing sensor (MR60BHA2) and the position radar (LD2450)
are supported in code but not wired; the voice model for pleasure is too slow on the Pi
(Wav2Small is the planned replacement). Without them the numbers lean on loudness and the voice's
acoustic readings. Replaying an album (playing a stored path back) is the next piece.

## Tests

```
cd player && uv run pytest
```
