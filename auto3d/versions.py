# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""↶ Previous versions - undo for finished movies.

Before the program changes a finished movie IN PLACE (🩺🔧 check & repair, 🎬 per-scene settings, 🎨 colour repair,
👎 scene redo), the version before is kept - moved (no copying, instant) into a "Previous versions" folder next to
the movie. ↶ Restore the old version puts it back (the job-complete window, ☰ Tools → ↶ Previous versions).
Kept for DAYS days, and only while the drive has room: when its free space drops under MIN_FREE, the oldest kept
versions on that drive go first. Nothing is ever kept when keeping it would fill the drive."""
import json
import os
import shutil
import time

DAYS = 7
MIN_FREE = 0.10                     # share of the drive that must stay free
FOLDER = "Previous versions"
ENABLED = True                      # ☰ Tools → ↶ Previous versions: "Keep the version before" (on)


def _index_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "previous_versions.json")


def _load():
    try:
        with open(_index_file(), encoding="utf-8") as f:
            return [e for e in json.load(f) if isinstance(e, dict)]
    except Exception:       # noqa
        return []


def _save(items):
    p = _index_file()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(items, f, indent=1)
    os.replace(p + ".tmp", p)


def _free_share(path):
    try:
        u = shutil.disk_usage(os.path.dirname(os.path.abspath(path)) or ".")
        return u.free / max(u.total, 1)
    except OSError:
        return 1.0


def keep(path, why="", log=print):
    """Move the current file aside (before it is replaced). -> the kept copy's path, or None."""
    if not ENABLED or not path or not os.path.exists(path):
        return None
    prune()
    if _free_share(path) < MIN_FREE:
        log("↶ The drive is nearly full - the version before is not kept this time.")
        return None
    folder = os.path.join(os.path.dirname(os.path.abspath(path)), FOLDER)
    base, ext = os.path.splitext(os.path.basename(path))
    kept = os.path.join(folder, f"{base} ({time.strftime('%Y-%m-%d %H-%M-%S')}){ext}")
    n = 2
    while os.path.exists(kept):                        # (two in the same second)
        kept = os.path.join(folder, f"{base} ({time.strftime('%Y-%m-%d %H-%M-%S')} {n}){ext}")
        n += 1
    try:
        os.makedirs(folder, exist_ok=True)
        os.rename(path, kept)                       # same drive: instant, no extra space while moving
    except OSError:
        return None
    items = _load()
    items.append({"original": os.path.abspath(path), "kept": kept, "time": time.time(), "why": why,
                  "size": os.path.getsize(kept)})
    _save(items)
    log(f"↶ The version before ({why or 'change'}) is kept for {DAYS} days: {kept}")
    return kept


def for_file(path):
    p = os.path.abspath(path)
    return [e for e in _load() if e["original"] == p and os.path.exists(e["kept"])]


def listing():
    return [e for e in sorted(_load(), key=lambda e: -e["time"]) if os.path.exists(e["kept"])]


def restore(entry, log=print):
    """Put the kept version back; the current one is kept in its place (so this can be undone too)."""
    cur = entry["original"]
    if os.path.exists(cur):
        keep(cur, "before ↶ restoring an older version", log=log)
    os.makedirs(os.path.dirname(cur), exist_ok=True)
    os.rename(entry["kept"], cur)
    _save([e for e in _load() if e["kept"] != entry["kept"]])
    log(f"↶ Restored the version from {time.strftime('%Y-%m-%d %H:%M', time.localtime(entry['time']))}: {cur}")
    return cur


def delete(entry):
    try:
        os.remove(entry["kept"])
    except OSError:
        pass
    _save([e for e in _load() if e["kept"] != entry["kept"]])


def prune(now=None):
    """Older than DAYS days, or the drive getting full: the oldest kept versions go."""
    now = now or time.time()
    items = _load()
    keepers = []
    for e in sorted(items, key=lambda e: e["time"]):
        if not os.path.exists(e["kept"]):
            continue
        if now - e["time"] > DAYS * 86400:
            try:
                os.remove(e["kept"])
            except OSError:
                keepers.append(e)
            continue
        keepers.append(e)
    for e in list(keepers):                          # oldest first while the drive is too full
        if _free_share(e["kept"]) >= MIN_FREE:
            continue
        try:
            os.remove(e["kept"])
            keepers.remove(e)
        except OSError:
            pass
    if len(keepers) != len(items):
        _save(keepers)
    return keepers


def replace_keeping(tmp, finished, why="", log=print):
    """os.replace(tmp, finished) - but the version before is kept (↶)."""
    kept = keep(finished, why, log) if os.path.exists(finished) else None
    try:
        os.replace(tmp, finished)
    except OSError:
        if kept and not os.path.exists(finished):        # put the old one back - nothing is lost
            os.rename(kept, finished)
        raise
    return kept
