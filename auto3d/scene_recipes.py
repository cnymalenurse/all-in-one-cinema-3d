# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎬 Per-scene settings on every tab - parts of a film made with another 📋 recipe of the same tab (a dark
scene with a gentler restore, the night scenes with another colour model, the credits upscaled less...).

The film is made with the tab's settings as always; then each part with its own recipe is made again from the
original with that recipe and put into the finished film (shot borders: you choose the times, or 🔍 picks them
from the film's scenes). Saved per video (settings\\scene_recipes); ↶ the version before is kept."""
import json
import os


def _file(video):
    from .colour_pins import _key
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "scene_recipes", _key(video) + ".json")


def load(video):
    try:
        with open(_file(video), encoding="utf-8") as f:
            return [p for p in json.load(f).get("parts", []) if len(p) == 3 and p[1] > p[0]]
    except Exception:       # noqa
        return []


def save(video, parts):
    p = _file(video)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    parts = sorted([[float(a), float(b), str(r)] for a, b, r in parts if b > a and r], key=lambda x: x[0])
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"video": os.path.basename(str(video)), "parts": parts}, f, indent=1)
    os.replace(p + ".tmp", p)
    return parts


def apply(tab, source, finished, base_settings, make_engine, log=print, progress=None, stop=None, parts=None,
          video=None):
    """Make every part of the finished film again with its recipe. -> how many parts were changed"""
    from . import recipes as R
    from .engines import key
    from .repair_video import remake
    from .config import FOLDERS
    from . import ffmpeg_io as fio
    parts = parts if parts is not None else load(video or source)
    off = float(getattr(base_settings, "time_offset", 0.0) or 0.0)     # ✂ a trimmed film: times of the clip
    dur = float(fio.probe(source).duration or 0)
    parts = [(max(0.0, a - off), min(dur, b - off), r) for a, b, r in parts if b - off > 0 and a - off < dur]
    if not parts:
        return 0
    tmp = os.path.join(FOLDERS["temp"], "scene_recipes")
    os.makedirs(tmp, exist_ok=True)
    fps = float(fio.probe(finished).fps or 24.0)
    fixes = []
    try:
        for i, (a, b, name) in enumerate(parts):
            if stop is not None and stop.is_set():
                raise InterruptedError
            try:
                rec = R.load(name)
            except Exception:       # noqa
                log(f"🎬 Recipe '{name}' not found - {a:.0f}-{b:.0f} s stays as it is.")
                continue
            if rec["tab"] != key(tab):
                log(f"🎬 Recipe '{name}' is for the {rec['tab']} tab - {a:.0f}-{b:.0f} s stays as it is.")
                continue
            s2 = R.settings_of(rec)
            if hasattr(s2, "time_offset"):
                s2.time_offset = off
            log(f"🎬 {a / 60:.1f}-{b / 60:.1f} min: made with the recipe '{name}'…")
            clip = remake(source, dict(a=a, b=b), s2, os.path.join(tmp, f"part{i}{os.path.splitext(finished)[1]}"),
                          make_engine, log)
            fixes.append(dict(f0=int(round(a * fps)), f1=int(round(b * fps)), clip=clip, dy=0.0, gain=1.0))
            if progress:
                progress(stage="🎬 Per-scene settings", fraction=(i + 1) / len(parts))
        if fixes:
            from .repair3d import rebuild
            from .repair_video import _stereo_tag
            rebuild(finished, fixes, None, log=log, progress=progress, stop=stop, stereo=_stereo_tag(finished),
                    stage="🎬 Putting the parts with their own settings into the film")
            log(f"🎬 {len(fixes)} part(s) made with their own recipe.")
        return len(fixes)
    finally:
        for f in os.listdir(tmp):
            try:
                os.remove(os.path.join(tmp, f))
            except OSError:
                pass
