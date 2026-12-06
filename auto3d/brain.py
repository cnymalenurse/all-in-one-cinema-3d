# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🧠 The program's brain - ONE file with everything every learning engine has learned.

The learning engines:
  🎬 3D memory (learn3d) · 🎨 colour learning (learn_colour) · 🤖 Claude Colorizer AI's knowledge (example photos,
  web, absorbed photos) · 👍 scene ratings · 👤 actor library · 🎓 colour tutor (every colour engine) · 🌙 fine-tuning
  progress · 🧠 every tab's engine (Restore, Upscale, Audio, All-in-One, 3D, Final step: speed, your choices,
  results) · 🎞 the film memory every tab shares · 🖼 AI Photos speed · ⚡ PC tuning.

They share what they know: every tab reads the 🎞 film memory (what each film is and what was already done to it),
the colour engines learn from Claude Colorizer AI (🎓 tutor), the 3D and colour engines read the 🔍 Smart analyse
results the other tabs made - and everything is in this one brain file:

  • 💾 after every job the brain is saved (Documents\\All In One Cinema 3D Deluxe - Restore\\🧠 Brain): the newest
    file plus one per day for 14 days - so learning is never lost, even if the program folder is deleted;
  • 📂 "Load a brain file" puts a brain back (this PC's brain is saved first) - e.g. on a new PC.
Learning and backups stay local; this module does not upload them."""
import hashlib
import io
import json
import os
import threading
import time
import zipfile

from .config import APP_NAME, APP_VERSION, FOLDERS

KIND = "aio3d-deluxe-brain"
EXT = ".a3dbrain"
KEEP_DAYS = 14
MAX_FILE = 200 * 1024 ** 2          # one learned file can't be bigger (protects against damaged / fake files)
_LOCK = threading.Lock()
_AFTER_LOCK = threading.Lock()

ENGINES = [   # (name, what it learned, the files it keeps - as named in the learning backup)
    ("🎬 3D memory", "speed of this PC, Studio 3D corrections, best settings per movie kind", ("settings/learn3d.json",)),
    ("🎨 Colour learning", "your taste, weak spots, approvals, repairs kept", ("settings/learn_colour.json",)),
    ("🤖 Claude Colorizer AI", "colours learned from example photos, the web and absorbed photos",
     ("folders/", "web/", "settings/absorb.json", "colour/")),
    ("👍 Scene ratings", "the looks you liked per kind of scene", ("settings/scene_ratings.json",)),
    ("👤 Actor library", "the people you named", ("settings/actor_library.json",)),
    ("🎓 Colour tutor", "what Claude Colorizer AI taught every colour engine", ("tutor/",)),
    ("🌙 Fine-tuning", "the overnight fine-tuning progress", ("settings/finetune.json",)),
    ("🧠 Tab engines + 🎞 film memory", "Restore, Upscale, Audio, All-in-One, 3D, Final step: speed, your choices, "
                                       "results; what every film is and what was done to it",
     ("settings/tab_learning.json",)),
    ("🖼 AI Photos", "speed of this PC, picture numbers", ("settings/ai_photo_speed.json", "settings/ai_photo_numbers.json")),
    ("⚡ PC tuning", "the fastest safe settings of this PC", ("settings/pc_tuning.json",)),
]


def brain_dir():
    from .learn_backup import restore_root
    d = os.path.join(restore_root(), "🧠 Brain")
    os.makedirs(d, exist_ok=True)
    return d


def latest_path():
    return os.path.join(brain_dir(), "All In One Cinema 3D Deluxe brain" + EXT)


def _state_file():
    return os.path.join(FOLDERS["settings"], "brain.json")


def state():
    try:
        with open(_state_file(), encoding="utf-8") as f:
            return json.load(f)
    except Exception:       # noqa
        return {}


def _save_state(st):
    p = _state_file()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(p + ".tmp", p)


def items():
    """(name in the brain, file on this PC) for every learned file of every engine."""
    from . import learn_backup as LB
    out = [(n, p) for n, p in LB._items() if not n.startswith(("prefs/", "pins/", "profiles/", "recipes/"))]
    try:
        out += [(n, p) for n, p in LB._big_items() if n.startswith("tutor/")]
    except Exception:       # noqa
        pass
    return out


def make(path=None, log=print):
    """Write the brain: one file with every engine's learned files + a manifest. -> path"""
    path = path or latest_path()
    files = {}
    with _LOCK:
        tmp = path + ".tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name, p in items():
                if os.path.isfile(p) and os.path.getsize(p) <= MAX_FILE:
                    with open(p, "rb") as f:
                        data = f.read()
                    z.writestr("learned/" + name, data)
                    files[name] = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
            engines = [dict(name=n, what=w, files=sorted(k for k in files if any(k.startswith(x) for x in fs)))
                       for n, w, fs in ENGINES]
            man = dict(kind=KIND, app=APP_NAME, version=APP_VERSION, date=time.strftime("%Y-%m-%d %H:%M"),
                       files=files, engines=engines)
            z.writestr("manifest.json", json.dumps(man, indent=1))
        os.replace(tmp, path)
    log(f"🧠 Brain saved ({len(files)} learned file(s), {_mb(path)}): {path}")
    return path


def _mb(p):
    return f"{os.path.getsize(p) / 1024 ** 2:.1f} MB"


def read_manifest(path):
    with zipfile.ZipFile(path) as z:
        man = json.loads(z.read("manifest.json"))
    if man.get("kind") != KIND:
        raise ValueError("this is not an All In One Cinema 3D Deluxe brain file")
    return man


def load(path, log=print):
    """📂 Put a brain back: this PC's brain is saved first, then every learned file of the brain is put in place."""
    from . import tab_learning_sync
    with tab_learning_sync.restore_guard():
        return _load_locked(path, log)


def _load_locked(path, log):
    man = read_manifest(path)
    known = dict(items())
    make(os.path.join(brain_dir(), f"Before loading {time.strftime('%Y-%m-%d %H-%M')}{EXT}"), log=lambda m: None)
    n = 0
    with zipfile.ZipFile(path) as z:
        for name, info in man.get("files", {}).items():
            dst = known.get(name)
            if not dst or ".." in name or name.startswith("/"):
                continue                                  # (only the learned files this version knows)
            data = z.read("learned/" + name)
            if len(data) > MAX_FILE or hashlib.sha256(data).hexdigest() != info.get("sha256"):
                log(f"🧠 {name}: damaged - skipped")
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst + ".tmp", "wb") as f:
                f.write(data)
            os.replace(dst + ".tmp", dst)
            n += 1
    _reset()
    from . import tab_learning_sync
    tab_learning_sync._merge_into_live(log)
    log(f"🧠 Brain loaded: {n} learned file(s) from {man.get('date', '?')} (version {man.get('version', '?')}).")
    return n


def _reset():
    try:
        from . import learn_backup
        learn_backup._reset_caches()
    except Exception:       # noqa
        pass
    try:
        from . import tab_learn
        tab_learn.reset_cache()
    except Exception:       # noqa
        pass
    try:
        from . import engine_tutor
        engine_tutor._CACHE.clear()
    except Exception:       # noqa
        pass


def prune():
    """The newest brain + the last one of each of the last KEEP_DAYS days."""
    d = brain_dir()
    days = sorted((f for f in os.listdir(d) if f.startswith("Brain ") and f.endswith(EXT)), reverse=True)
    seen = set()
    for f in days:
        day = f[6:16]
        if day in seen or len(seen) >= KEEP_DAYS:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
        else:
            seen.add(day)


def after_job(app=None, log=print):
    """Save the local brain and learning backup after a job."""
    def work():
        try:
            with _AFTER_LOCK:
                st = state()
                st["jobs"] = int(st.get("jobs", 0)) + 1
                make(log=lambda m: None)
                day = os.path.join(brain_dir(), f"Brain {time.strftime('%Y-%m-%d')}{EXT}")
                import shutil
                shutil.copy2(latest_path(), day)
                prune()
                st["saved"] = time.time()
                _save_state(st)
                try:
                    from . import learn_backup
                    learn_backup.backup(log=lambda m: None, reason="after a job")
                except Exception as exc:       # noqa
                    log("Learning archive backup failed: {}".format(exc))
        except Exception as e:      # noqa
            log(f"🧠 (brain not saved this time: {type(e).__name__})")
    th = threading.Thread(target=work, daemon=True, name="brain-save")
    th.start()
    return th


def summary():
    """[(engine, plain words)] for the 🧠 window."""
    have = dict(items())
    rows = []
    for name, what, fs in ENGINES:
        files = [n for n in have if any(n.startswith(x) for x in fs)]
        size = sum(os.path.getsize(have[n]) for n in files if os.path.isfile(have[n]))
        rows.append((name, (what + (f" - {size / 1024:.0f} kB learned" if size else " - nothing learned yet"))))
    try:
        from . import tab_learn
        rows += [("   " + a, b) for a, b in tab_learn.summary()]
    except Exception:       # noqa
        pass
    return rows
