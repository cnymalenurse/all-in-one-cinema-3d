# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📚 Colour learning memory - the colorizer learns from every film it colorizes and keeps it for the next ones.

Saved in settings\\learn_colour.json (small, plain text; delete it to start fresh). What it learns, and what for:
1. YOUR TASTE - the model + look you pick in step 5, per film era (1920s ... 1970s, or "unknown"). Step 5 then
   puts ★ on (and pre-selects) the look you chose most for that kind of film.
2. EACH MODEL'S WEAK SPOTS - how often a model's films needed flicker / drift repairs in step 9. The next film with
   that model starts with more colour stability (up to +0.2), so fewer repairs are needed.
3. WHAT YOU APPROVE - your step 10 decisions per kind of repair. A kind you have rejected 3+ times and approved in
   under 30% of cases is no longer applied (still checked and shown in the log), so you aren't asked about what you
   don't want.
4. REAL COLOURS FROM YOUR FILMS - from every film you approved, up to 30 frames that had NO defect are saved as
   extra example photos (📂 Objects\\Learned from your films, at most 2000 in all - delete any you don't like);
   Claude Colorizer AI learns from them at the next start, like from the other example photos. Only approved,
   defect-free frames are used, so it doesn't learn its own mistakes.
5. THIS PC'S SPEED - frames per second per model / Fast mode / picture size, for an honest expected time (step 7)."""
import json
import os
import threading
import time

from .config import FOLDERS

FILE = os.path.join(FOLDERS["settings"], "learn_colour.json")
LEARNED_SUB = "Learned from your films"
FRAMES_PER_FILM = 30
MAX_LEARNED = 2000
_LOCK = threading.Lock()
_D = {}


def _blank():
    return {"version": 1, "films": 0, "taste": {}, "models": {}, "review": {}, "speed": {}, "area": {}}


def load():
    with _LOCK:
        if not _D:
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
            _D.update(d)
        return _D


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
    with _LOCK:
        _D.clear()
    try:
        os.remove(FILE)
    except OSError:
        pass


def era_key(path):
    """'1940s' etc. from the file name / tags (era.py), else 'unknown'."""
    try:
        from .era import era_for_year, year_of
        y = year_of(path, None)
        e = era_for_year(y) if y else None
        return str(e) if e else "unknown"
    except Exception:       # noqa
        return "unknown"


# ------------------------------------------------------------------ 1. taste
def remember_choice(path, key, label):
    t = load()["taste"].setdefault(era_key(path), {})
    v = t.setdefault(key, {"n": 0, "label": label})
    v["n"] += 1
    v["label"] = label
    save()


def suggested(path):
    """(key, label, times) of the look chosen most for this kind of film, or None (needs 2+ choices)."""
    t = load()["taste"].get(era_key(path)) or load()["taste"].get("unknown") or {}
    if not t:
        return None
    key, v = max(t.items(), key=lambda kv: kv[1]["n"])
    return (key, v.get("label", key), v["n"]) if v["n"] >= 2 else None


# ------------------------------------------------------------------ 2. weak spots per model
def remember_defects(model, report):
    if not model or not report or not report.get("frames"):
        return
    m = load()["models"].setdefault(model, {"films": 0, "flicker": 0.0, "drift": 0.0})
    n, fr = m["films"], float(report["frames"])
    for k in ("flicker", "drift"):                    # (💓 pulsing counts as flicker: the colours are unsteady)
        share = min(1.0, (report["counts"].get(k, 0) + (report["counts"].get("pulse", 0) if k == "flicker" else 0)) / fr)
        m[k] = round((m[k] * n + share) / (n + 1), 5)
    m["films"] = n + 1
    save()


def stability_boost(model):
    """Extra colour stability (0..0.2) for a model whose films often needed flicker / drift repairs."""
    m = load()["models"].get(model)
    if not m or m.get("films", 0) < 1:
        return 0.0
    share = float(m.get("flicker", 0)) + float(m.get("drift", 0))
    return round(min(0.2, share * 8.0), 2)            # e.g. 1 % of frames repaired -> +0.08


# ------------------------------------------------------------------ 2b. 🩺 repairs you approved -> the colorizer
# Every kind of colour repair you KEEP is remembered per colour model (how much of the film needed it). The next
# film coloured with that model is then corrected while it is being coloured - so the same mistake is made less.
FIX_KINDS = ("blotch", "bleed", "grey", "green", "red", "greenc", "patchy", "face", "shade")
FIX_GAIN = 12.0            # 1 % of the frames repaired -> 12 % of the full correction
FIX_FULL = 0.08            # 8 %+ of the frames repaired -> the full correction


def remember_repairs(model, report):
    """A repair you kept: how much of the film needed each kind of repair (per colour model)."""
    if not model or not report or not report.get("frames"):
        return
    fr = float(report["frames"])
    m = load()["models"].setdefault(model, {"films": 0, "flicker": 0.0, "drift": 0.0})
    n = int(m.get("fix_films", 0))
    counts = report.get("counts") or {}
    for k in FIX_KINDS:
        share = min(1.0, counts.get(k, 0) / fr)
        m["fix_" + k] = round((float(m.get("fix_" + k, 0.0)) * n + share) / (n + 1), 5)
    m["fix_films"] = n + 1
    save()


def corrections(model):
    """{kind: 0..1} how strongly the colorizer corrects each mistake while colouring with this model - from the
    repairs you kept locally."""
    m = load()["models"].get(model) or {}
    out = {}
    for k in FIX_KINDS:
        v = float(m.get("fix_" + k, 0.0) or 0.0)
        if v > 0.002:                                    # (a frame here and there is not a habit)
            out[k] = round(min(1.0, v * FIX_GAIN if v < FIX_FULL else 1.0), 3)
    return out


def remember_area_fixes(model, manual_n, auto_n):
    """🖌 Areas you fixed yourself (counted per colour model - which model needed hand fixes)."""
    e = load()["area"].setdefault(model or "any video", {"manual": 0, "auto": 0})
    e["manual"] += int(manual_n)
    e["auto"] += int(auto_n)
    save()


def learn_repaired(path, report, folder=None, read=None, log=print, n=FRAMES_PER_FILM):
    """🩺 Frames that NEEDED a repair, taken from the repaired video you kept: the right colours exactly where the
    AI got them wrong. Saved as example photos ("fix_…") - and for the overnight fine-tuning. -> how many."""
    from .claude_color import OBJECTS_DIR
    folder = folder or os.path.join(OBJECTS_DIR, LEARNED_SUB)
    os.makedirs(folder, exist_ok=True)
    have = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]
    room = max(0, MAX_LEARNED - len(have))
    flags = (report or {}).get("flags") or []
    fps = float((report or {}).get("fps") or 24)
    fixed = [i for i, f in enumerate(flags) if f]
    if not fixed or not room:
        return 0
    k = min(n, room, len(fixed))
    step = max(1, len(fixed) // k)
    pick = fixed[step // 2::step][:k]
    if read is None:
        from . import ffmpeg_io as fio
        info = fio.probe(path)
        frames = fio.read_frames_at(info, [i / fps for i in pick], workers=4)
    else:
        frames = read(path, [i / fps for i in pick])
    import cv2
    base = "".join(c if c.isalnum() else "_" for c in os.path.splitext(os.path.basename(path))[0])[:40]
    saved = 0
    for i, fr in zip(pick, frames):
        if fr is None or fr.mean() < 12 or fr.mean() > 243:
            continue
        h, w = fr.shape[:2]
        s = min(1.0, 1024 / max(h, w))
        small = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr
        out = os.path.join(folder, f"fix_{base}_{i:07d}.jpg")
        try:
            from PIL import Image
            from .ai_examples import MAX_BYTES
            from .example_download import save_small
            save_small(Image.fromarray(small), out, limit=MAX_BYTES)
        except Exception:      # noqa
            cv2.imwrite(out, cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        try:                                           # 🌙 also practised (3x as often) in the night fine-tuning
            from .finetune import add_picture
            add_picture(fr, f"fix_{base}_{i:07d}.jpg")
        except Exception:      # noqa
            pass
        saved += 1
    if saved:
        log(f"📚 {saved} repaired frame(s) of {os.path.basename(path)} kept as lessons - the right colours where "
            "the AI went wrong (example photos + overnight fine-tuning).")
    return saved


# ------------------------------------------------------------------ 3. what you approve
def remember_decision(counts, saved):
    r = load()["review"]
    for k, v in (counts or {}).items():
        if v:
            e = r.setdefault(k, {"yes": 0, "no": 0})
            e["yes" if saved else "no"] += 1
    save()


def skip_kinds():
    """Repairs you keep rejecting -> not applied any more (still checked)."""
    out = set()
    mine = load()["review"]
    for k, e in mine.items():
        yes = e.get("yes", 0)
        no = e.get("no", 0)
        if no >= 3 and yes / max(yes + no, 1) < 0.3:
            out.add(k)
    return out


# ------------------------------------------------------------------ 4. real colours from your films
def learn_frames(path, report, folder=None, read=None, log=print, n=FRAMES_PER_FILM):
    """Save up to n defect-free frames of an approved film as example photos -> how many were saved."""
    from .claude_color import OBJECTS_DIR
    folder = folder or os.path.join(OBJECTS_DIR, LEARNED_SUB)
    os.makedirs(folder, exist_ok=True)
    have = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]
    room = max(0, MAX_LEARNED - len(have))
    if not room:
        return 0
    flags = (report or {}).get("flags") or []
    fps = float((report or {}).get("fps") or 24)
    good = [i for i, f in enumerate(flags) if not f]
    if not good:
        return 0
    step = max(1, len(good) // max(1, min(n, room)))
    pick = good[step // 2::step][:min(n, room)]
    if read is None:
        from . import ffmpeg_io as fio
        info = fio.probe(path)
        frames = fio.read_frames_at(info, [i / fps for i in pick], workers=4)
    else:
        frames = read(path, [i / fps for i in pick])
    import cv2
    base = "".join(c if c.isalnum() else "_" for c in os.path.splitext(os.path.basename(path))[0])[:40]
    saved = 0
    for i, fr in zip(pick, frames):
        if fr is None:
            continue
        h, w = fr.shape[:2]
        s = min(1.0, 1024 / max(h, w))
        if s < 1:
            fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        out = os.path.join(folder, f"film_{base}_{i:07d}.jpg")
        try:                                           # 🗜 at most 125 KB, like every AI picture
            from PIL import Image
            from .ai_examples import MAX_BYTES
            from .example_download import save_small
            save_small(Image.fromarray(fr), out, limit=MAX_BYTES)
        except Exception:      # noqa
            cv2.imwrite(out, cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        saved += 1
    if saved:
        log(f"📚 {saved} defect-free frames of {os.path.basename(path)} saved as example photos "
            f"(📂 Objects\\{LEARNED_SUB}) - Claude Colorizer AI learns from them at the next start.")
    return saved


# ------------------------------------------------------------------ 5. speed
def size_class(h):
    return "4k" if h >= 1600 else "hd" if h >= 900 else "720" if h >= 650 else "sd"


def remember_speed(model, fast, height, fps):
    if not fps or fps <= 0:
        return
    k = f"{model}|fast{int(bool(fast))}|{size_class(height)}"
    sp = load()["speed"]
    v = sp.get(k, {"fps": None, "n": 0})
    a = max(1.0 / (v["n"] + 1), 0.3)
    sp[k] = {"fps": round(fps if v["fps"] is None else v["fps"] * (1 - a) + fps * a, 3), "n": v["n"] + 1}
    save()


def expected_fps(model, fast, height):
    v = load()["speed"].get(f"{model}|fast{int(bool(fast))}|{size_class(height)}")
    return (float(v["fps"]), int(v["n"])) if v else (None, 0)


def film_done():
    load()["films"] = int(load().get("films", 0)) + 1
    load()["last"] = time.strftime("%Y-%m-%d")
    save()


def summary():
    d = load()
    t = sum(v["n"] for e in d["taste"].values() for v in e.values())
    return (f"📚 Colour memory: {d.get('films', 0)} film(s) colorized, {t} look choices, "
            f"{len(d['models'])} model(s) measured, {sum(e.get('yes', 0) + e.get('no', 0) for e in d['review'].values())} "
            f"repair decisions, {sum(int(v.get('fix_films', 0)) for v in d['models'].values())} kept repair(s) learned")
