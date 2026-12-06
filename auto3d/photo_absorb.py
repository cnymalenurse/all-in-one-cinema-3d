# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🗜 Learn, then let go: once Claude Colorizer AI has learned a photo, the photo can be deleted to save space.

What a photo teaches is added to a permanent knowledge file (models\\colorize\\claude_examples\\_web_learning\\
absorbed_knowledge.npz - fixed-size colour tables, a few KB, part of the 💾 learning backup), and then the photo is
deleted from its folder (People, Objects, Places and Landscapes, Animals and their 🎨 AI folders). Claude Colorizer AI
keeps everything it learned - the photos are simply not needed any more.

  • A small sample of real (not AI) photos is kept - BENCH_KEEP people + BENCH_KEEP objects - for the 📊 colour
    benchmark, which needs real colours to test against.
  • A photo is only counted after it was really deleted (a photo that can't be deleted stays and is learned the
    normal way - never twice).
  • The small lists IMPORTS.csv / GENERATED.csv stay, so the same photo imported again is recognised.
  • 🎨 AI-created photos are ALWAYS deleted once learned (they can be made again any time) - except the newest
    AI_BUFFER in each folder (~12 MB), so a bad recent batch can still be deleted by you and un-learned.
  • Your own / imported / downloaded photos: only when switched on on the 🎨 AI Photos tab (asked once). The trade-off: a deleted photo can't be studied again
    if a future version learns in a better way - the knowledge stays, the picture is gone."""
import json
import os

BENCH_KEEP = 30
AI_BUFFER = 100          # newest AI photos kept per folder (a bad recent batch can still be taken back)


def _settings_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "absorb.json")


def is_on():
    try:
        with open(_settings_file(), encoding="utf-8") as f:
            return bool(json.load(f).get("on", False))
    except Exception:       # noqa
        return False


def set_on(on):
    os.makedirs(os.path.dirname(_settings_file()), exist_ok=True)
    with open(_settings_file(), "w", encoding="utf-8") as f:
        json.dump({"on": bool(on)}, f)


def knowledge_path():
    from .claude_color import EX_DIR
    d = os.path.join(EX_DIR, "_web_learning")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "absorbed_knowledge.npz")


def load():
    """What was learned from photos that were deleted afterwards (claude_color.Learned) or None."""
    p = knowledge_path()
    if not os.path.exists(p):
        return None
    try:
        from .learn_backup import load_learned
        return load_learned(p)
    except Exception:       # noqa
        return None


def _save(x):
    import numpy as np
    p = knowledge_path()
    tmp = p + ".tmp.npz"
    np.savez_compressed(tmp, obj_sum=x.obj_sum, obj_n=x.obj_n, skin_sum=x.skin_sum, skin_n=x.skin_n, grp=x.grp,
                        photos=np.array(x.photos))
    os.replace(tmp, p)


def bench_sample(people, objects):
    """The real photos kept for the colour benchmark."""
    from .ai_examples import is_generated
    keep = set()
    for paths in (people, objects):
        real = [p for p in sorted(paths) if not is_generated(os.path.basename(p))
                and "Learned from your films" not in p.split(os.sep)]
        keep |= set(real[:BENCH_KEEP])
    return keep


def recent_ai(paths, n=None):
    """The newest n AI-created photos in each folder (kept for a while, so a bad batch can still be removed)."""
    from .ai_examples import is_generated
    n = AI_BUFFER if n is None else n
    by_dir = {}
    for p in paths:
        if is_generated(p):
            by_dir.setdefault(os.path.dirname(p), []).append(p)
    keep = set()
    for ps in by_dir.values():
        def age(p):
            try:
                return os.path.getmtime(p)
            except OSError:
                return 0.0
        keep |= set(sorted(ps, key=lambda p: (age(p), p), reverse=True)[:n]) if n > 0 else set()
    return keep


def absorb(learned, people, objects, log=print, only_ai=False):
    """learned = exactly what was learned from these people + objects photos. The photos (all but the benchmark
    sample) are deleted and what they taught goes into the permanent knowledge. Returns what the photos that are
    STILL in the folders teach (to be used as the folder knowledge from now on)."""
    from .claude_color import Learned, _signature
    from .ai_examples import is_generated
    keep = (set() if only_ai else bench_sample(people, objects)) | recent_ai(people + objects)
    gone, failed = [], []
    for p in people + objects:
        if p in keep or (only_ai and not is_generated(p)):
            continue
        try:
            os.remove(p)
            gone.append(p)
        except OSError:
            failed.append(p)
    if not gone:
        return learned
    staying_p = [p for p in people if p not in gone]
    staying_o = [p for p in objects if p not in gone]
    # what the deleted photos taught = everything learned minus what the staying photos teach
    stay = Learned()
    if staying_p or staying_o:
        stay.learn(staying_p, staying_o, log=lambda m: None)
    taught = Learned()
    for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
        setattr(taught, f, getattr(learned, f) - getattr(stay, f))
    taught.photos = (max(0, learned.photos[0] - stay.photos[0]), max(0, learned.photos[1] - stay.photos[1]))
    a = load()
    if a is not None:
        for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
            setattr(taught, f, getattr(taught, f) + getattr(a, f))
        taught.photos = (taught.photos[0] + a.photos[0], taught.photos[1] + a.photos[1])
    _save(taught)
    try:
        stay.save(_signature(staying_p + staying_o))       # the folder knowledge = only what is still there
    except Exception:       # noqa
        pass
    log(f"  🗜 {len(gone)} learned{' AI-created' if only_ai else ''} photo(s) deleted to save space - what they taught is kept"
        f" ({sum(taught.photos)} photos' worth of colour knowledge in all)"
        + (f"; {len(failed)} could not be deleted and stay" if failed else "")
        + (f"; the newest {AI_BUFFER} AI photos per folder are kept for now" if AI_BUFFER else "") + ".")
    return stay


def add(taught, log=print):
    """Add what some photos taught (claude_color.Learned) to the permanent knowledge - for photos that are learned
    and not kept (e.g. 📥 imported photos whose name was already taken)."""
    if taught is None or not sum(taught.photos):
        return
    a = load()
    if a is not None:
        for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
            setattr(taught, f, getattr(taught, f) + getattr(a, f))
        taught.photos = (taught.photos[0] + a.photos[0], taught.photos[1] + a.photos[1])
    _save(taught)
