# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""💾 Backup and restore of everything the program has learned - so learning is never lost.

The backup lives OUTSIDE the program folder, in the program's own restore folder
Documents\\All In One Cinema 3D Deluxe - Restore (Learning backups, Fine-tuning, Error reports), so it
survives uninstalling, deleting or reinstalling the program. Installing (or reinstalling - a newer, the same or
an older version) finds it by itself - in every Documents / OneDrive folder - and puts back every learned file
that is missing (restore_missing); the uninstaller makes one last backup first and never touches this folder.
Also kept: 📍 colour pins, 🎨 colour profiles, your settings, and - copied next to the backups, not zipped every
time - the 🌙 fine-tuned colour model and its training pictures.

What is backed up - ONLY what was learned (small - usually well under 5 MB), from every tab:
  • 🎬 3D tab: the 3D learning memory (speed of this PC, Studio 3D corrections, best settings per movie kind);
  • 🎨 Colorize: everything below, plus 👤 the actor library, 👍/👎 scene ratings, the colour benchmark's tuning,
    📍 colour pins, 🎨 colour profiles and the 🌙 fine-tuned model (next to the backups);
  • 🎨 AI Photos: the speed of this PC, picture numbers, which photos were imported / learned already;
  • your settings on every tab (only restored when this PC has none).
  • 🧠 every tab's learning engine (Restore, Upscale, Audio, All-in-One, 3D, Final step): speed, your choices,
    results and the 🎞 film memory shared by all tabs (settings\\tab_learning.json).
  Also next to the backups: 🎓 the colour tutor's tables (what Claude Colorizer AI taught each colour engine).
  Not backed up (they rebuild by themselves): caches, AI models, temporary files, logs.
In detail:
  • 🌐 what Claude Colorizer AI learned from the web (knowledge + progress + the list of photos already studied),
  • 🤖 what it learned from the example-photo folders (its colour tables - restored only when those folders are
    empty, e.g. after a fresh install; otherwise it simply learns from the photos again),
  • 🎨 the colour learning memory (your taste, weak spots, approvals, speed) and 🎬 the 3D learning memory,
  • AI-photo speeds and picture numbers.
The photos themselves are not in the backup (they can be gigabytes) - use 📂 to copy those folders if you want.

Backups are made automatically every 10 minutes while the program runs, when it closes and after web learning (only
when something changed); the newest KEEP and one per day for the last DAYS days are kept. "Restore…" puts a backup back (the current state is backed up first)."""
import hashlib
import json
import os
import sys
import time
import zipfile

KEEP = 10
RESTORE_NAME = "All In One Cinema 3D Deluxe - Restore"     # 💾 the program's own restore folder (Documents)
FOLDER_NAME = "Learning backups"                            # in it: the learning backups
OLD_NAMES = ("All In One Cinema 3D Deluxe - Learning Backup",)  # where earlier versions kept them
_OVERRIDE = {"dir": None}          # tests


def documents():
    home = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    docs = os.path.join(home, "Documents")
    if sys.platform == "win32":
        try:                                        # the real Documents folder (it can be moved, e.g. OneDrive)
            import ctypes
            from ctypes import wintypes
            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
                docs = buf.value
        except Exception:       # noqa
            pass
    return docs


def restore_root():
    """💾 Documents\\All In One Cinema 3D Deluxe - Restore - everything kept OUTSIDE the program folder (the
    uninstaller never touches it): Learning backups, Fine-tuning, Error reports."""
    if _OVERRIDE["dir"]:
        return os.path.dirname(_OVERRIDE["dir"])
    return os.path.join(documents(), RESTORE_NAME)


def backup_dir():
    if _OVERRIDE["dir"]:
        return _OVERRIDE["dir"]
    return os.path.join(restore_root(), FOLDER_NAME)


def move_old_backups(log=print):
    """Backups an earlier version kept in Documents\\...Learning Backup move into the restore folder."""
    import shutil
    if _OVERRIDE["dir"]:
        return 0
    n = 0
    for old in OLD_NAMES:
        src = os.path.join(documents(), old)
        if not os.path.isdir(src):
            continue
        for root, _, files in os.walk(src):
            rel = os.path.relpath(root, src)
            for f in files:
                dst_dir = backup_dir() if rel == "." else os.path.join(restore_root(), rel)
                os.makedirs(dst_dir, exist_ok=True)
                dst = os.path.join(dst_dir, f)
                try:
                    if not os.path.exists(dst):
                        shutil.move(os.path.join(root, f), dst)
                        n += 1
                except OSError:
                    pass
        try:
            if not any(fs for _, _, fs in os.walk(src)):    # everything moved: the old (empty) folder goes
                shutil.rmtree(src)
        except OSError:
            pass
    if n:
        log(f"💾 {n} earlier backup file(s) moved into {restore_root()}.")
    return n


def _items():
    """(name inside the backup, file on this PC) for every learning file."""
    from .claude_color import EX_DIR, PRIOR_FILE
    from .config import FOLDERS
    out = []
    web = os.path.join(EX_DIR, "_web_learning")
    for f in ("knowledge.npz", "progress.json", "seen.bin", "sources.csv"):
        out.append((f"web/{f}", os.path.join(web, f)))
    out.append(("folders/folder_knowledge.npz", PRIOR_FILE))
    out.append(("web/restored_folder_knowledge.npz", os.path.join(web, "restored_folder_knowledge.npz")))
    out.append(("web/absorbed_knowledge.npz", os.path.join(web, "absorbed_knowledge.npz")))
    out.append(("settings/absorb.json", os.path.join(FOLDERS["settings"], "absorb.json")))
    for f in ("learn_colour.json", "learn3d.json", "ai_photo_speed.json", "ai_photo_numbers.json",
              "actor_library.json", "scene_ratings.json", "finetune.json", "updates.json",
              "scouted_models.json", "pc_tuning.json", "tab_learning.json",
              "brain.json"):
        out.append((f"settings/{f}", os.path.join(FOLDERS["settings"], f)))
    out.append(("prefs/settings.json", os.path.join(FOLDERS["settings"], "settings.json")))   # your choices
    try:                                                   # 🤖 the colour benchmark's tuning (trust per model)
        from .colour_bench import TUNING_FILE
        out.append(("colour/claude_tuning.json", TUNING_FILE))
    except Exception:       # noqa
        pass
    try:                                                   # 📥 which photos were imported / learned already
        from . import claude_color as _cc
        for key, d in (("people", _cc.PEOPLE_DIR), ("objects", _cc.OBJECTS_DIR),
                       ("places", getattr(_cc, "PLACES_DIR", None)), ("animals", getattr(_cc, "ANIMALS_DIR", None))):
            if d:
                out.append((f"imports/{key}/IMPORTS.csv", os.path.join(d, "IMPORTS.csv")))
    except Exception:       # noqa
        pass
    for sub, folder in (("pins", os.path.join(FOLDERS["settings"], "colour_pins")), ("profiles", _profile_dir()),
                        ("recipes", os.path.join(FOLDERS["settings"], "recipes"))):
        if folder and os.path.isdir(folder):              # 📍 colour pins, 🎨 colour profiles (small files)
            for root, _, files in os.walk(folder):
                for f in files:
                    full = os.path.join(root, f)
                    if os.path.getsize(full) <= 5 * 1024 ** 2 and not f.endswith((".tmp", ".part")):
                        rel = os.path.relpath(full, folder).replace(os.sep, "/")
                        out.append((f"{sub}/{rel}", full))
    return out


def _profile_dir():
    try:
        from .color_profiles import PROFILE_DIR
        return PROFILE_DIR
    except Exception:       # noqa
        return None


# ------------------------------------------------------------------ 🌙 big learned files (not zipped every time)
BIG = "Fine-tuning"


def _big_items():
    """(name in the backup folder, file on this PC) - the fine-tuned colour model and its training pictures."""
    try:
        from . import finetune as FT
    except Exception:       # noqa
        return []
    out = [("ddcolor_tiny_tuned.pth", FT.tuned_path())]
    try:
        out += [("data/" + os.path.basename(p), p) for p in FT.pictures()]
    except Exception:       # noqa
        pass
    try:                                                 # 🎓 what the colour tutor taught each engine
        from .engine_tutor import tutor_dir
        d = tutor_dir()
        out += [("tutor/" + f, os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".npz")
                and not f.endswith(".tmp.npz")]
    except Exception:       # noqa
        pass
    return out


def mirror_big(log=print):
    """Keep a copy of the big learned files next to the backups (copied only when new or changed)."""
    import shutil
    d = os.path.join(restore_root(), BIG)
    n = 0
    want = set()
    for name, src in _big_items():
        if not os.path.exists(src):
            continue
        dst = os.path.join(d, *name.split("/"))
        want.add(os.path.normcase(dst))
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src) \
                and os.path.getmtime(dst) >= os.path.getmtime(src):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst + ".part")
        os.replace(dst + ".part", dst)
        n += 1
    data = os.path.join(d, "data")                       # training pictures the program let go of
    if os.path.isdir(data) and want:
        for f in os.listdir(data):
            p = os.path.join(data, f)
            if os.path.normcase(p) not in want:
                try:
                    os.remove(p)
                except OSError:
                    pass
    if n:
        log(f"💾 {n} fine-tuning file(s) kept next to the learning backups.")
    return n


def restore_big(log=print, folder=None):
    """Put the big learned files back where they are missing (never over files that are there)."""
    import shutil
    d = os.path.join(folder, BIG) if folder else os.path.join(restore_root(), BIG)
    if not os.path.isdir(d):
        return 0
    n = 0
    for name, dst in _big_items_targets():
        src = os.path.join(d, *name.split("/"))
        if os.path.exists(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst + ".part")
            os.replace(dst + ".part", dst)
            n += 1
    if n:
        log(f"💾 {n} fine-tuning file(s) restored (the fine-tuned colour model and its training pictures).")
    return n


def _big_items_targets():
    from . import finetune as FT
    out = [("ddcolor_tiny_tuned.pth", FT.tuned_path())]
    d = os.path.join(restore_root(), BIG, "data")
    if os.path.isdir(d):
        from .colorize import COLOR_DIR
        dd = os.path.join(COLOR_DIR, "finetune", "data")
        out += [("data/" + f, os.path.join(dd, f)) for f in os.listdir(d) if f.endswith(".jpg")]
    d = os.path.join(restore_root(), BIG, "tutor")
    if os.path.isdir(d):                                 # 🎓 the colour tutor's tables
        from .engine_tutor import tutor_dir
        out += [("tutor/" + f, os.path.join(tutor_dir(), f)) for f in os.listdir(d) if f.endswith(".npz")]
    return out


def _fingerprint(items):
    h = hashlib.sha1()
    for name, path in items:
        if name.startswith(("folders/", "prefs/")):
            continue            # (recomputed at every start / just your choices - not a reason for a new backup)
        if os.path.exists(path):
            h.update(name.encode())
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def list_backups(search=False):
    """Newest first: [(path, manifest dict)]. search=True: every backup folder found on this PC (another
    Documents folder, OneDrive, another user's install of the program...)."""
    dirs = backup_dirs() if search else [backup_dir()]
    out = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.startswith("learning-") and f.endswith(".zip"):
                p = os.path.join(d, f)
                try:
                    with zipfile.ZipFile(p) as z:
                        m = json.loads(z.read("manifest.json"))
                except Exception:       # noqa
                    continue
                out.append((p, m))
    out.sort(key=lambda pm: os.path.basename(pm[0]), reverse=True)     # (the name holds date and time)
    return out


def backup_dirs():
    """🔎 Where learning backups can be on this PC: the Documents folder (wherever Windows keeps it), the
    user's other Documents / OneDrive folders, Public Documents and the old place in the user folder."""
    import glob
    home = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    cands = [backup_dir()]
    roots = [documents(), os.path.join(home, "Documents"), home]
    for pat in ("OneDrive*", "OneDrive*/*"):
        roots += glob.glob(os.path.join(home, pat, "Documents")) + glob.glob(os.path.join(home, pat))
    pub = os.environ.get("PUBLIC")
    if pub:
        roots.append(os.path.join(pub, "Documents"))
    for r in roots:
        cands.append(os.path.join(r, RESTORE_NAME, FOLDER_NAME))
        cands += [os.path.join(r, o) for o in OLD_NAMES]
    seen, out = set(), []
    for c in cands:
        k = os.path.normcase(os.path.abspath(c))
        if k not in seen and os.path.isdir(c):
            seen.add(k)
            out.append(c)
    return out


def _summary():
    s = {}
    try:
        from .web_learn import Knowledge
        k = Knowledge.load()
        s["web_photos"] = sum(k.state[c]["photos"] for c in k.state)
    except Exception:       # noqa
        pass
    for key, f in (("colour_films", "learn_colour.json"), ("films_3d", "learn3d.json")):
        try:
            from .config import FOLDERS
            with open(os.path.join(FOLDERS["settings"], f), encoding="utf-8") as fh:
                d = json.load(fh)
            s[key] = int(d.get("films", d.get("movies", 0)) or 0) if isinstance(d, dict) else 0
        except Exception:       # noqa
            pass
    try:
        import numpy as np
        from .claude_color import PRIOR_FILE
        s["folder_photos"] = int(sum(np.load(PRIOR_FILE)["photos"]))
    except Exception:       # noqa
        pass
    return s


def _auto_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "learn_backup.json")


def auto_on():
    """💾 Automatic backups (every 10 minutes, when the program closes, after web learning) - on unless switched off."""
    try:
        import json
        with open(_auto_file(), encoding="utf-8") as f:
            return bool(json.load(f).get("auto", True))
    except Exception:       # noqa
        return True


def set_auto(on):
    import json
    os.makedirs(os.path.dirname(_auto_file()), exist_ok=True)
    with open(_auto_file(), "w", encoding="utf-8") as f:
        json.dump({"auto": bool(on)}, f)


def backup(log=print, reason="manual", force=False):
    """Make a backup now. Returns its path, or None when nothing changed since the last one (or nothing learned),
    or when automatic backups are switched off (force=True - 💾 Back up now, before a restore - always backs up)."""
    if not force and not auto_on():
        return None
    items = [(n, p) for n, p in _items() if os.path.exists(p)]
    if not any(not n.startswith("prefs/") for n, _ in items):
        return None                                     # (only your settings - nothing learned yet)
    fp = _fingerprint(items)
    old = list_backups()
    if old and old[0][1].get("fingerprint") == fp and not force:
        return None
    d = backup_dir()
    os.makedirs(d, exist_ok=True)
    try:
        from .config import APP_NAME, APP_VERSION
    except Exception:       # noqa
        APP_NAME, APP_VERSION = "All In One Cinema 3D Deluxe", ""
    man = {"app": APP_NAME, "version": APP_VERSION, "date": time.strftime("%Y-%m-%d %H:%M"), "reason": reason,
           "fingerprint": fp, "files": [n for n, _ in items], **_summary()}
    name = time.strftime("learning-%Y-%m-%d_%H-%M-%S.zip")
    path = os.path.join(d, name)
    tmp = path + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, p in items:
            z.write(p, n)
        z.writestr("manifest.json", json.dumps(man, indent=1))
        z.writestr("READ ME.txt", "Learning backup of All In One Cinema 3D Deluxe.\r\nTo restore it: open the program, "
                   "🎨 AI Photos tab → 💾 Restore… and choose this file.\r\n")
    os.replace(tmp, path)
    prune()
    try:
        mirror_big(log)
    except Exception:       # noqa
        pass
    log(f"💾 Learning backed up ({reason}): {path}")
    return path


DAYS = 14          # besides the newest KEEP: the last backup of each of the last DAYS days


def prune():
    """Keep the newest KEEP backups and one per day for the last DAYS days (with a backup every 10 minutes the
    newest ones would otherwise push older days out within hours)."""
    keep, days = set(), set()
    allb = list_backups()
    for i, (p, m) in enumerate(allb):
        day = os.path.basename(p)[9:19]                # learning-YYYY-MM-DD_…
        if i < KEEP:
            keep.add(p)
        if day not in days and len(days) < DAYS:
            days.add(day)
            keep.add(p)
    for p, _ in allb:
        if p not in keep:
            try:
                os.remove(p)
            except OSError:
                pass


def describe(m):
    bits = [m.get("date", "?")]
    if m.get("web_photos"):
        bits.append(f"{m['web_photos']} web photos learned")
    if m.get("folder_photos"):
        bits.append(f"{m['folder_photos']} example photos learned")
    if m.get("colour_films"):
        bits.append(f"{m['colour_films']} colorized films remembered")
    if m.get("films_3d"):
        bits.append(f"{m['films_3d']} 3D films remembered")
    if m.get("version"):
        bits.append(f"version {m['version']}")
    return " · ".join(bits)


def _folders_have_photos():
    try:
        from .claude_color import example_photos
        p, o = example_photos()
        return len(p) + len(o) > 0
    except Exception:       # noqa
        return False


def restore(path, log=print):
    """Put a backup back. The current state is backed up first. Returns the manifest."""
    from . import tab_learning_sync
    with tab_learning_sync.restore_guard():
        return _restore_locked(path, log)


def _restore_locked(path, log):
    with zipfile.ZipFile(path) as z:
        m = json.loads(z.read("manifest.json"))
        names = set(z.namelist())
        try:
            backup(log=log, reason="before restore", force=True)
        except Exception:       # noqa
            pass
        dest = dict(_items())
        has_photos = _folders_have_photos()
        for n in names:
            if n in ("manifest.json", "READ ME.txt"):
                continue
            target = dest.get(n) or _new_target(n)
            if n == "prefs/settings.json" and target and os.path.exists(target):
                continue                                  # (your current choices stay)
            if n == "folders/folder_knowledge.npz":
                if has_photos:
                    log("  🤖 Your example-photo folders have photos - Claude Colorizer AI learns from them again "
                        "(the backed-up folder knowledge is not needed).")
                    continue
                target = dest["web/restored_folder_knowledge.npz"]       # kept and added to what it knows
            if not target or ".." in n:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            data = z.read(n)
            with open(target + ".part", "wb") as f:
                f.write(data)
            os.replace(target + ".part", target)
    _reset_caches()
    from . import tab_learning_sync
    tab_learning_sync._merge_into_live(log)
    log(f"💾 Learning restored from {os.path.basename(path)} ({describe(m)}).")
    return m


def _new_target(n):
    """Where a backed-up 📍 pin / 🎨 profile file goes (they are not in _items() when this PC has none yet)."""
    from .config import FOLDERS
    sub, _, rel = n.partition("/")
    if ".." in rel or not rel:
        return None
    if sub == "pins":
        return os.path.join(FOLDERS["settings"], "colour_pins", *rel.split("/"))
    if sub == "recipes":
        return os.path.join(FOLDERS["settings"], "recipes", *rel.split("/"))
    if sub == "profiles" and _profile_dir():
        return os.path.join(_profile_dir(), *rel.split("/"))
    return None


def restore_missing(log=print):
    try:
        move_old_backups(log)
    except Exception:       # noqa
        pass
    from . import tab_learning_sync
    with tab_learning_sync.restore_guard():
        n = _restore_missing(log)
        tab_learning_sync._merge_into_live(log)
        return n


def _restore_missing(log=print):
    """💾 Automatic (new install, reinstall - any version): every learned file that is MISSING on this PC is put
    back from the newest backup that has it - nothing that is already here is overwritten, nothing is asked.
    Returns the number of files restored."""
    backs = list_backups(search=True)
    if not backs:
        return 0
    dest = dict(_items())
    has_photos = _folders_have_photos()
    done, n = set(), 0
    for path, m in backs:                                # newest first: each file from the newest backup with it
        try:
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if name in ("manifest.json", "READ ME.txt") or name in done or ".." in name:
                        continue
                    target = dest.get(name) or _new_target(name)
                    if name == "folders/folder_knowledge.npz":
                        if has_photos:
                            done.add(name)
                            continue
                        target = dest["web/restored_folder_knowledge.npz"]
                    done.add(name)
                    if not target or os.path.exists(target):
                        continue
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with open(target + ".part", "wb") as f:
                        f.write(z.read(name))
                    os.replace(target + ".part", target)
                    n += 1
        except Exception as e:      # noqa
            log(f"  (backup {os.path.basename(path)} skipped: {type(e).__name__})")
    for d in {os.path.dirname(x) for x in backup_dirs()} | {restore_root()}:
        try:
            n += restore_big(log, folder=d)
        except Exception:       # noqa
            pass
    if n:
        _reset_caches()
        log(f"💾 {n} learned file(s) restored automatically from the learning backup "
            f"({describe(backs[0][1])}) - nothing has to be learned again.")
    return n


def _reset_caches():
    """What the program had loaded is read again from the restored files."""
    for mod, attr in (("auto3d.learn_colour", "_D"), ("auto3d.learn3d", "_DATA")):
        try:
            c = getattr(sys.modules[mod], attr, None)
            if isinstance(c, dict):
                c.clear()
        except Exception:       # noqa
            pass
    from . import tab_learn, tab_learning_sync
    tab_learn.reset_cache()
    tab_learning_sync.reset_initialization()
    try:
        from . import claude_color
        claude_color._RUN["full"] = False                  # learn again (with the restored knowledge)
    except Exception:       # noqa
        pass


def fresh_install():
    """No learning on this PC yet (new install / reinstall) but a backup exists -> its (path, manifest)."""
    if any(os.path.exists(p) for n, p in _items() if not n.startswith("folders/")):
        return None
    b = list_backups()
    return b[0] if b else None


def load_learned(path):
    """A backed-up colour table (claude_color.Learned) - used for the restored folder knowledge."""
    import numpy as np
    from .claude_color import Learned
    d = np.load(path)
    x = Learned()
    for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
        if f in d and d[f].shape == getattr(x, f).shape:
            setattr(x, f, d[f].astype(np.float64))
    x.photos = tuple(int(v) for v in d["photos"]) if "photos" in d else (0, 0)
    return x


def zip_bytes_ok(path):
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None and "manifest.json" in z.namelist()
    except Exception:       # noqa
        return False


if __name__ == "__main__":          # the installer / uninstaller:  python -m auto3d.learn_backup --backup | --restore
    args = sys.argv[1:]
    try:
        if "--backup" in args:
            print(backup(reason="before uninstalling" if "--uninstall" in args else "installer", force=True)
                  or "nothing learned yet")
        if "--restore" in args:
            print(f"{restore_missing()} file(s) restored")
    except Exception as e:      # noqa  (never stops an install / uninstall)
        print(f"learning backup: {type(e).__name__}: {e}")

