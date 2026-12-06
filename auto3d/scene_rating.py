# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""👍 / 👎 Rate the scenes of a colorized film - 👎 scenes are coloured again with another colour model, and Claude
Colorizer AI learns which model suits which kind of scene.

After automatic colorizing (step 10), a window shows one picture of every scene of the finished film. Every scene is
👍 unless you press 👎. The 👎 scenes are colorized again - only those time ranges, from the black & white original -
with the colour model that has done best on that KIND of scene so far (dark / normal / bright scenes; with nothing
learned yet: the next model on the list), and put back into the finished film (sound kept). The finished film is only
replaced when that worked.

What you rate is remembered (settings\\scene_ratings.json, part of the 💾 learning backup):
    for each model and kind of scene: how many 👍 and 👎 - the next 👎 scene of that kind goes to the best model."""
import copy
import json
import os

KINDS = ("dark", "normal", "bright")


def groups(scenes, duration=None, min_len=20.0, max_n=300):
    """Scenes to rate: very short shots are joined with the next ones until a piece is at least min_len seconds (a
    film has 1,000+ shots - nobody rates them one by one); at most max_n pieces. [(start s, end s)]"""
    sc = sorted((float(a), float(b)) for a, b in (scenes or []) if b > a)
    if not sc and duration:
        sc = [(0.0, float(duration))]
    if not sc:
        return []
    total = sc[-1][1] - sc[0][0]
    min_len = max(min_len, total / max_n)
    out = []
    for a, b in sc:
        if out and (out[-1][1] - out[-1][0] < min_len):
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    if len(out) > 1 and out[-1][1] - out[-1][0] < min_len / 2:      # a short last piece joins the one before
        out[-2] = (out[-2][0], out[-1][1])
        out.pop()
    return out


def kind_of(frame_rgb):
    """The kind of scene from one picture (brightness): dark (night / interiors), normal, bright (daylight)."""
    import numpy as np
    m = float(np.asarray(frame_rgb, np.float32).mean()) / 255.0
    return "dark" if m < 0.28 else "bright" if m > 0.58 else "normal"


def _file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "scene_ratings.json")


def load():
    try:
        with open(_file(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:       # noqa
        return {}


def remember(model, ratings, log=print):
    """ratings: [(kind, good: bool)] for scenes coloured by `model`."""
    d = load()
    m = d.setdefault(model, {})
    for kind, good in ratings:
        k = m.setdefault(kind, {"up": 0, "down": 0})
        k["up" if good else "down"] += 1
    os.makedirs(os.path.dirname(_file()), exist_ok=True)
    with open(_file() + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(_file() + ".tmp", _file())
    downs = sum(1 for _, g in ratings if not g)
    log(f"👍 {len(ratings) - downs} / 👎 {downs} scene(s) remembered for {model.split(' (')[0]}.")


def score(model, kind, d=None):
    """How well a model did on this kind of scene: (up + 1) / (up + down + 2) - 0.5 when nothing is known."""
    d = d if d is not None else load()
    k = (d.get(model) or {}).get(kind) or {}
    up, down = k.get("up", 0), k.get("down", 0)
    return (up + 1) / (up + down + 2)


def candidates():
    """Colour models that can be used (installed, shown in the menus)."""
    from .colorize import COLOR_MODELS, model_path
    out = []
    for name, info in COLOR_MODELS.items():
        if info.get("hidden"):
            continue
        if info.get("kind") == "claude":
            out.append(name)
            continue
        try:
            if model_path(name, download=False) is not None:
                out.append(name)
        except Exception:       # noqa
            continue
    return out


def pick_other(current, kind, options=None, d=None):
    """The model for a 👎 scene of this kind: the best-rated one that is not the model that just failed."""
    opts = [m for m in (options if options is not None else candidates()) if m != current]
    if not opts:
        return None
    d = d if d is not None else load()
    order = {m: i for i, m in enumerate(opts)}
    return max(opts, key=lambda m: (score(m, kind, d), -order[m]))


# ------------------------------------------------------------------ redo the 👎 scenes
def redo(source, finished, bad, settings, log=print, progress=None, stop=None, make_engine=None, encoder=None):
    """bad: [(start s, end s, model)] -> the finished film rebuilt with those scenes coloured again. Returns True."""
    import numpy as np
    from . import ffmpeg_io as fio
    from .config import FOLDERS
    from .quicktest import _cut
    if not bad:
        return False
    if make_engine is None:
        from .colorize import Colorizer

        def make_engine(s):
            return Colorizer(s, log=log, stop_event=stop)
    tmp = os.path.join(FOLDERS["temp"], "scene_redo")
    os.makedirs(tmp, exist_ok=True)
    src_info, fin = fio.probe(source), fio.probe(finished)
    fps = fin.fps or src_info.fps or 24.0
    clips = []
    for i, (a, b, model) in enumerate(sorted(bad)):
        if stop is not None and stop.is_set():
            raise InterruptedError
        log(f"👎 Scene {a / 60:.1f}-{b / 60:.1f} min: colouring it again with {model.split(' (')[0]}…")
        cut = _cut(source, a, b - a, os.path.join(tmp, f"scene{i}.mkv"), src_info)
        s2 = copy.copy(settings)
        s2.model = model
        if hasattr(s2, "time_offset"):
            s2.time_offset = float(a)
        if not getattr(s2, "pins_video", ""):
            s2.pins_video = source                       # 📍 the pins of the whole film
        out = os.path.join(tmp, f"scene{i}_colour.mkv")
        make_engine(s2).convert(cut, out)
        clips.append((int(round(a * fps)), int(round(b * fps)), out))
        if progress:
            progress(stage="👎 Colouring the scenes again", fraction=(i + 1) / (len(bad) + 1))
    # put them into the finished film (picture only; sound, subtitles and chapters copied)
    W, H = fin.width - fin.width % 2, fin.height - fin.height % 2
    if encoder is None:
        try:
            from . import hardware
            encoder = fio.pick_encoder("auto", W, hardware.detect().encoders)
        except Exception:       # noqa
            encoder = fio.pick_encoder("auto", W, ())
    bitrate = max(4_000_000, int(os.path.getsize(finished) * 8 / max(fin.duration, 1) * 1.1))
    tmp_video = os.path.join(tmp, "rebuilt.video.mkv")
    rd = fio.FrameReader(fin, 0, None, size=(W, H))
    wr = fio.AsyncWriter(tmp_video, W, H, fin.fps_str, encoder, bitrate)
    readers = [[f0, f1, fio.FrameReader(fio.probe(p), 0, None, size=(W, H))] for f0, f1, p in clips]
    idx, k, swapped = 0, 0, 0
    try:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError
            batch = rd.read(24)
            if batch is None:
                break
            out = []
            for fr in batch:
                while k < len(readers) and (readers[k][2] is None or idx >= readers[k][1]):
                    if readers[k][2] is not None:       # this scene is over -> the next one
                        readers[k][2].close()
                        readers[k][2] = None
                    k += 1
                frame = fr
                if k < len(readers) and idx >= readers[k][0]:
                    got = readers[k][2].read(1)
                    if got is None:                     # the new scene clip is used up (keep the old frames)
                        readers[k][2].close()
                        readers[k][2] = None
                    else:
                        frame = got[0]
                        swapped += 1
                out.append(frame)
                idx += 1
            wr.write(np.stack(out))
        wr.close()
    except BaseException:
        wr.abort()
        raise
    finally:
        rd.close()
        for _, _, r in readers:
            if r is not None:
                r.close()
    tmp_out = os.path.join(tmp, "rebuilt" + os.path.splitext(finished)[1])
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", tmp_video, "-i", finished, "-map", "0:v:0",
                 "-map", "1:a?", "-map", "1:s?", "-map_chapters", "1", "-c", "copy", tmp_out])
    if r.returncode != 0:
        raise RuntimeError("Could not rebuild the film: " + (r.stderr or "")[-300:])
    from .versions import replace_keeping
    replace_keeping(tmp_out, finished, "👎 scenes coloured again", log=log)  # ↶ the version before is kept
    for p in os.listdir(tmp):
        try:
            os.remove(os.path.join(tmp, p))
        except OSError:
            pass
    log(f"👎 {len(bad)} scene(s) coloured again ({swapped} frames) - the finished film is updated.")
    return True
