# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎬 Per-scene look (automatic colorizing): one look for the film, gently adapted to each scene - like a
colourist grading scene by scene instead of one grade for the whole film.

The middle frame of every scene is measured:
  night / dark scenes      -> a little cooler and calmer colour (moonlight, lamplight shadows)
  bright daylight scenes   -> a touch warmer (sunlight)
  everything else          -> exactly the chosen look
The changes are small on purpose (the chosen style stays recognisable) and only apply inside each scene."""
import numpy as np

NIGHT_Y, DAY_Y, DAY_CONTRAST = 0.26, 0.58, 0.55
NIGHT = (-0.20, 0.85)          # (warmth change, colour strength x)
DAY = (0.06, 1.0)
MAX_SCENES = 400


def classify(frame):
    """frame: HxWx3 uint8 -> "night", "day" or "" (the chosen look as it is)."""
    y = frame.astype(np.float32).mean(2) / 255.0
    mean = float(y.mean())
    contrast = float(np.percentile(y, 98) - np.percentile(y, 2))
    if mean < NIGHT_Y:
        return "night"
    if mean > DAY_Y and contrast > DAY_CONTRAST:
        return "day"
    return ""


def tweaks(path, scenes, log=print, read=None):
    """scenes [(start s, end s)] -> [[start, end, warmth change, colour x]] for the scenes that need it."""
    from . import ffmpeg_io as fio
    if not scenes:
        return []
    scenes = list(scenes)[:MAX_SCENES]
    times = [(a + b) / 2 for a, b in scenes]
    if read is None:
        info = fio.probe(path)
        frames = fio.read_frames_at(info, times, workers=6)
    else:
        frames = read(times)
    out, counts = [], {"night": 0, "day": 0}
    for (a, b), f in zip(scenes, frames):
        if f is None:
            continue
        kind = classify(f)
        if kind:
            counts[kind] += 1
            w, s = NIGHT if kind == "night" else DAY
            out.append([round(float(a), 3), round(float(b), 3), w, s])
    if out:
        log(f"🎬 Per-scene look: {counts['night']} night/dark scene(s) a little cooler and calmer, "
            f"{counts['day']} daylight scene(s) a touch warmer - the rest exactly as chosen.")
    return out
