# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚙ Every tab's job without its window - for 📋 recipes, the command line, the 📁 watch folder, 🎬 per-scene
settings and the A/B compare: the same engines the tabs use, with the same file names."""
import dataclasses
import os
import time

TABS = {             # key: (name, settings class, engine, file-name suffix)
    "3d": ("3D", "config:JobSettings", "pipeline:Converter", None),
    "colorize": ("Colorize", "colorize:ColorSettings", "colorize:Colorizer", "Colorized"),
    "restore": ("Restore", "restore:RestoreSettings", "restore:Restorer", "Restored"),
    "upscale": ("Upscale", "restore:RestoreSettings", "restore:Restorer", "Upscaled"),
    "allinone": ("All-in-One", "allinone:AIOSettings", "allinone:AllInOne", "Remastered"),
    "audio": ("Audio", "audio:AudioSettings", "audio:AudioEngine", "Sound"),
}
ALIASES = {"color": "colorize", "colour": "colorize", "3D": "3d", "aio": "allinone", "all-in-one": "allinone",
           "sound": "audio"}
# 🏷 the step letter added to the end of the movie title, so every step's result can sit in the same folder:
# Movie.mp4 -> Movie R.mp4 -> Movie R U.mp4 -> Movie R U C.mp4 -> Movie R U C A.mp4 -> Movie R U C A 3D (FSBS).mkv
LETTERS = {"restore": "R", "upscale": "U", "colorize": "C", "audio": "A", "3d": "3D"}


def step_name(base, tab):
    """'Movie' -> 'Movie R' (restore), 'Movie U' (upscale), ... 'Movie 3D' (3D)."""
    return f"{base} {LETTERS[key(tab)]}"


def name_3d(base, preset, layout):
    """'Movie 3D (FSBS)', 'Movie 3D (Cinema FSBS)', 'Movie 3D (PopOut HOU)'."""
    kind = {"cinema": "Cinema ", "popout": "PopOut "}.get(preset, "")
    return f"{step_name(base, '3d')} ({kind}{layout})"


def key(tab):
    t = str(tab).strip()
    return ALIASES.get(t, ALIASES.get(t.lower(), t.lower()))


def _load(spec):
    import importlib
    mod, name = spec.split(":")
    return getattr(importlib.import_module("." + mod, __package__), name)


def settings_class(tab):
    return _load(TABS[key(tab)][1])


def settings_from(tab, d=None):
    """A tab's settings object from a dict (unknown keys ignored, missing ones = defaults)."""
    cls = settings_class(tab)
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in (d or {}).items() if k in names})


def to_dict(s):
    try:
        return dataclasses.asdict(s)
    except Exception:       # noqa
        return dict(getattr(s, "__dict__", {}))


def make(tab, settings, log=print, progress=None, stop=None):
    eng = _load(TABS[key(tab)][2])
    return eng(settings, log=log, progress=progress or (lambda **k: None), stop_event=stop)


def out_path(tab, src, settings, out_dir=""):
    """The finished file's name - as the tab names it."""
    k = key(tab)
    folder = out_dir or os.path.dirname(os.path.abspath(src))
    base = os.path.splitext(os.path.basename(src))[0]
    if k == "3d":
        from .config import FORMATS
        lay = FORMATS.get(settings.output_format, ("", "SBS"))[1]
        return os.path.join(folder, f"{name_3d(base, settings.preset, lay)}.{settings.container}")
    fmt = getattr(settings, "output_format", "mp4") or "mp4"
    if k in LETTERS:
        return os.path.join(folder, f"{step_name(base, k)}.{fmt}")
    return os.path.join(folder, f"{base} ({TABS[k][3]}).{fmt}")


def run(tab, src, settings, out_dir="", log=print, progress=None, stop=None, out=None):
    """Run one job like the tab does. -> the finished file"""
    out = out or out_path(tab, src, settings, out_dir)
    started = time.monotonic()
    engine = make(tab, settings, log, progress, stop)
    ret = engine.convert(src, out)
    result = ret if isinstance(ret, str) and ret and os.path.exists(ret) else out
    if os.path.isfile(result) and not (stop and stop.is_set()):
        from . import tab_learning_sync
        tab_learning_sync.observe_job("color" if key(tab) == "colorize" else key(tab),
                                      src, settings, time.monotonic() - started,
                                      output=result, log=log,
                                      components=getattr(engine, "completed_steps", ()))
    return result
