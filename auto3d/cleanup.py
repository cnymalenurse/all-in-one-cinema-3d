# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🧹 Cleanup (version 1.3.6) - files the program no longer needs are deleted by itself: after every job and at
every start, and only while no job runs.

Deleted:
  • scratch work of finished steps: check & repair clips, colour repairs, per-scene parts, A/B compares, sound
    previews, 30-second test clips and tests, update and model-scout trial downloads, final-step work folders;
  • saved progress of a job that was stopped and NOT continued within 14 days (it can't be continued any more
    anyway once the movie or settings changed - and it can be many GB);
  • old logs (the newest 40 sessions and 40 crash notes are kept), old update backups (newest 3 kept), shared
    learning files already sent (newest 5 kept), sent problem reports (newest 30 kept).
Never deleted: your movies and finished videos, settings, learned files, the Restore folder's learning backups,
error reports (they keep their own 200), models, previous versions (they keep their own 7 days) - and the saved
progress of a stopped job for 14 days, so ▶ Start can continue it."""
import glob
import os
import shutil
import tempfile
import threading
import time

from .config import FOLDERS

SCRATCH = ("repair3d", "repair3d_clips", "repair_clips", "colour_repair", "scene_recipes", "ab_compare",
           "audio_preview", "update_trials", "model_scout")
SCRATCH_PREFIX = ("repair_audio",)
RESUME_DAYS = 14
LOG_KEEP, FAULT_KEEP = 40, 40
SYS_TEMP_PREFIX = ("aio3d_final_", "aio3d_test_", "deluxe_update_")
SYS_TEMP_DIRS = ("All In One Cinema 3D Deluxe - test encodes",)
DAY = 86400


def _size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    n = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try:
                n += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return n


def _rm(p):
    n = _size(p)
    try:
        if os.path.isdir(p):
            shutil.rmtree(p)
        else:
            os.remove(p)
        return n
    except OSError:
        try:                                             # (Windows: a file still open - later)
            from .diskspace import _remember
            _remember(p)
        except Exception:       # noqa
            pass
        return 0


def _age(p, now):
    try:
        return now - os.path.getmtime(p)
    except OSError:
        return 0


def _newest_first(paths):
    return sorted(paths, key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0, reverse=True)


def scratch(now=None, temp=None):
    """Scratch work of finished steps (in the program's temp folder and Windows' temp folder). -> bytes freed"""
    now = now or time.time()
    temp = temp or FOLDERS["temp"]
    freed = 0
    if os.path.isdir(temp):
        for name in os.listdir(temp):
            p = os.path.join(temp, name)
            if _age(p, now) < 120:                       # (just made: a job that only started may be using it)
                continue
            if name in SCRATCH or name.startswith(SCRATCH_PREFIX):
                freed += _rm(p)
            elif os.path.isfile(p) and _age(p, now) > 3600:          # trimmed test clips, parts left over
                freed += _rm(p)
    st = tempfile.gettempdir()
    for p in glob.glob(os.path.join(st, "*")):
        n = os.path.basename(p)
        if (n.startswith(SYS_TEMP_PREFIX) or n in SYS_TEMP_DIRS) and _age(p, now) > 3600:
            freed += _rm(p)
    return freed


def stale_progress(now=None, temp=None, days=RESUME_DAYS):
    """Saved progress of stopped jobs that were not continued for `days`. -> bytes freed"""
    now = now or time.time()
    temp = temp or FOLDERS["temp"]
    freed = 0
    if not os.path.isdir(temp):
        return 0
    for name in os.listdir(temp):
        p = os.path.join(temp, name)
        if os.path.isdir(p) and name not in SCRATCH and not name.startswith(SCRATCH_PREFIX):
            newest = max([_age(os.path.join(r, f), now) * -1 for r, _, fs in os.walk(p) for f in fs] or
                         [-_age(p, now)])
            if -newest > days * DAY:                     # nothing in it was touched for `days`
                freed += _rm(p)
    return freed


def keep_newest(pattern, n):
    freed = 0
    for p in _newest_first(glob.glob(pattern))[n:]:
        freed += _rm(p)
    return freed


def old_records():
    """Logs, update backups, sent sharing files and reports beyond what is worth keeping. -> bytes freed"""
    freed = 0
    logs = FOLDERS.get("logs") or os.path.join(os.path.dirname(FOLDERS["settings"]), "logs")
    freed += keep_newest(os.path.join(logs, "session_*.log"), LOG_KEEP)
    freed += keep_newest(os.path.join(logs, "fault-*.txt"), FAULT_KEEP)
    try:
        from .learn_backup import restore_root
        r = restore_root()
        freed += keep_newest(os.path.join(r, "Update backups", "*"), 3)
        freed += keep_newest(os.path.join(r, "Shared learning", "*.a3dshare"), 5)
        freed += keep_newest(os.path.join(r, "Error reports", "Sent (anonymous)", "*.txt"), 30)
    except Exception:       # noqa
        pass
    return freed


# Test pictures (320 x 180, a drawn test film "Film (Colorized)") that slipped into the example photos of versions up
# to 1.3.8. They are not real colours, so they are removed once (only these exact small files).
SHIPPED_TEST_FRAMES = tuple(f"film_Film__Colorized__{n:07d}.jpg" for n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 23, 24, 25, 26, 27, 28, 29, 40, 41, 42))


def shipped_test_frames(log=print):
    """-> files removed (bytes)."""
    try:
        from .claude_color import OBJECTS_DIR
        from .learn_colour import LEARNED_SUB
    except Exception:       # noqa
        return 0
    d = os.path.join(OBJECTS_DIR, LEARNED_SUB)
    freed = n = 0
    for name in SHIPPED_TEST_FRAMES:
        p = os.path.join(d, name)
        try:
            size = os.path.getsize(p)
        except OSError:
            continue
        if size > 8 * 1024:                              # (a real frame of a real film is much bigger)
            continue
        try:
            from PIL import Image
            with Image.open(p) as im:
                if im.size != (320, 180):
                    continue
            os.remove(p)
            freed, n = freed + size, n + 1
        except Exception:       # noqa
            continue
    if n:
        log(f"🧹 {n} test picture(s) that came with an earlier version were removed from the example photos.")
    return freed


def run(log=print, full=False, busy=None):
    """After a job (scratch) / at start (full: also stale progress and old records). Never while a job runs."""
    if busy is not None and busy():
        return 0
    freed = scratch()
    if full:
        freed += stale_progress() + old_records() + shipped_test_frames(log)
    try:
        from .diskspace import finish_pending
        finish_pending(log=lambda m: None)
    except Exception:       # noqa
        pass
    if freed > 20 * 1024 ** 2:
        log(f"🧹 Cleaned up {freed / 1024 ** 3:.2f} GB of files the program no longer needs.")
    return freed


def later(app, full=False, delay_ms=5000):
    """Run in the background a moment after a job (or at start) - waits while a job is running."""
    def go():
        def bg():
            try:
                run(log=app._log, full=full, busy=app.busy_tool)
            except Exception:       # noqa
                pass
        if app.busy_tool():
            app.after(10 * 60_000, go)                   # a job is running: try again later
            return
        threading.Thread(target=bg, daemon=True, name="cleanup").start()
    try:
        app.after(delay_ms, go)
    except Exception:       # noqa
        pass
