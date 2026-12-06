# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📚 3D learning memory - the 3D converter gets faster the more movies it processes.

Saved in settings\\learn3d.json (small, plain text). Nothing in it changes the 3D picture quality - it only stops the
program from repeating work it already did on earlier movies:

1. SPEED SETTINGS for this PC: the fastest depth batch size for each graphics card + depth model(s) + detail + picture
   size is measured once and remembered (and made smaller for good if the graphics memory ever ran out) - later
   movies skip the measuring.
2. THIS PC'S REAL SPEED: frames per second for each kind of job (model, detail, speed mode, Studio 3D, picture size)
   and how long each Studio 3D step takes - for an honest time estimate before a movie starts.
3. STARTING CORRECTIONS: the corrections Studio 3D finally kept on earlier movies (3D strength per scene, motion
   steadiness, edge refinement) for each 3D setting and picture size - a new movie starts from them, so fewer scenes
   need correcting and fewer blocks need converting a second time.
4. WASTED WORK: if the scene segmentation hardly ever finds people, sky or ground in your movies, it runs less often
   (it is checked again during every movie and turned back up when it finds them)."""
import json
import os
import threading

from .config import FOLDERS

FILE = os.path.join(FOLDERS["settings"], "learn3d.json")
_LOCK = threading.Lock()
_DATA = {}


def _blank():
    return {"version": 1, "movies": 0, "batch": {}, "speed": {}, "studio": {}, "seg": {}, "steps": {}}


def load():
    with _LOCK:
        if not _DATA:
            d = _blank()
            try:
                with open(FILE, encoding="utf-8") as f:
                    got = json.load(f)
                if isinstance(got, dict) and got.get("version") == 1:
                    for k in d:
                        if isinstance(got.get(k), type(d[k])):
                            d[k] = got[k]
            except (OSError, ValueError):
                pass
            _DATA.update(d)
        return _DATA


def save():
    d = load()
    with _LOCK:
        try:
            os.makedirs(os.path.dirname(FILE), exist_ok=True)
            tmp = FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
            os.replace(tmp, FILE)
        except OSError:
            pass


def reset():
    """Forget everything (used by tests and if a user wants a fresh start)."""
    with _LOCK:
        _DATA.clear()
    try:
        os.remove(FILE)
    except OSError:
        pass


def _ema(old, new, n, cap=0.3):
    """Running average that settles (each new movie counts 1/(n+1), at least `cap`)."""
    if old is None:
        return new
    a = max(1.0 / (n + 1), cap)
    return old * (1 - a) + new * a


def size_class(h):
    return "4k" if h >= 1600 else "hd" if h >= 900 else "720" if h >= 650 else "sd"


# ------------------------------------------------------------ 1. speed settings
def batch_get(key):
    v = load()["batch"].get(key)
    return int(v) if v else None


def batch_put(key, b):
    load()["batch"][key] = int(b)
    save()


# ------------------------------------------------------------ 2. this PC's speed
def speed_get(key):
    v = load()["speed"].get(key)
    return (float(v["fps"]), int(v["n"])) if v else (None, 0)


def speed_put(key, fps):
    if not fps or fps <= 0:
        return
    s = load()["speed"]
    v = s.get(key, {"fps": None, "n": 0})
    s[key] = {"fps": round(_ema(v["fps"], float(fps), v["n"]), 3), "n": v["n"] + 1}
    save()


def steps_put(gpu, ms):
    """ms: {step name: milliseconds per frame}."""
    st = load()["steps"].setdefault(gpu, {})
    for k, v in ms.items():
        if v and v > 0:
            o = st.get(k)
            st[k] = round(v if o is None else o * 0.7 + v * 0.3, 2)
    save()


def steps_get(gpu):
    return dict(load()["steps"].get(gpu, {}))


# ------------------------------------------------------------ 3. starting corrections
def studio_get(key):
    return dict(load()["studio"].get(key, {}))


def studio_put(key, scale, alpha, guided):
    s = load()["studio"]
    v = s.get(key, {"n": 0})
    n = v["n"]
    s[key] = {"scale": round(_ema(v.get("scale"), float(scale), n), 4),
              "alpha": round(_ema(v.get("alpha"), float(alpha), n), 4),
              "guided": round(_ema(v.get("guided"), float(guided), n), 4), "n": n + 1}
    save()


def studio_nudge(key, factor):
    """The finished-file 3D check found it too strong: start this setting a little gentler (never below 80%)."""
    s = load()["studio"]
    v = s.get(key)
    if v is None:
        v = s[key] = {"scale": 1.0, "alpha": 0.5, "guided": 0.45, "n": 1}
    v["scale"] = round(max(0.8, float(v.get("scale", 1.0)) * float(factor)), 4)
    save()


# ------------------------------------------------------------ 4. wasted work
def seg_get(gpu):
    v = load()["seg"].get(gpu)
    return (float(v["useful"]), int(v["n"])) if v else (None, 0)


def seg_put(gpu, useful):
    s = load()["seg"]
    v = s.get(gpu, {"useful": None, "n": 0})
    s[gpu] = {"useful": round(_ema(v["useful"], float(useful), v["n"]), 4), "n": v["n"] + 1}
    save()


def movie_done():
    load()["movies"] = int(load().get("movies", 0)) + 1
    save()


def movies():
    return int(load().get("movies", 0))


def fmt_time(sec):
    """⏱ A processing time: 0D 01H 23M 45S (timefmt.py)."""
    from .timefmt import dhms
    return dhms(max(0, sec or 0))
