# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Hard-drive housekeeping: free-space check before a job, temp-folder size and cleanup."""
import os
import shutil

from .config import FOLDERS


def folder_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def temp_size_gb():
    return folder_size(FOLDERS["temp"]) / 1024 ** 3


def clear_temp():
    """Delete all temporary/resume files. Returns GB freed."""
    freed = temp_size_gb()
    for name in os.listdir(FOLDERS["temp"]):
        p = os.path.join(FOLDERS["temp"], name)
        shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
    return freed


PENDING = os.path.join(FOLDERS["settings"], "pending_delete.json")


def _force(func, path, _exc):
    """rmtree helper: read-only files (Windows) are made writable and deleted again."""
    import stat
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def remove_job_files(path, log=print, tries=5, wait=1.0):
    """🧹 Delete one finished job's working files (3D blocks, depth / subtitle-depth data, AI pieces) for sure:
    read-only files are unlocked, and files Windows still has open (player, antivirus scan) are tried again a few
    times. Anything that still can't be deleted is deleted when the program next starts.
    Returns GB freed."""
    import time
    if not path or not os.path.exists(path):
        return 0.0
    size = folder_size(path) if os.path.isdir(path) else os.path.getsize(path)
    for k in range(tries):
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, onerror=_force)
            else:
                os.remove(path)
        except OSError:
            pass
        if not os.path.exists(path):
            break
        time.sleep(wait * (k + 1))
    left = (folder_size(path) if os.path.isdir(path) else os.path.getsize(path)) if os.path.exists(path) else 0
    freed = max(0, size - left) / 1024 ** 3
    if left:
        _remember(path)
        log(f"🧹 {freed:.2f} GB of working files deleted; {left / 1024 ** 3:.2f} GB are still in use by another "
            "program and will be deleted when the program next starts")
    else:
        log(f"🧹 Working files deleted ({freed:.2f} GB freed)")
    return freed


def _remember(path):
    import json
    try:
        with open(PENDING, encoding="utf-8") as f:
            items = json.load(f)
    except (OSError, ValueError):
        items = []
    if path not in items:
        items.append(path)
    try:
        os.makedirs(os.path.dirname(PENDING), exist_ok=True)
        with open(PENDING, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=1)
    except OSError:
        pass


def finish_pending(log=print):
    """At program start: delete working files that were still in use when their job finished."""
    import json
    try:
        with open(PENDING, encoding="utf-8") as f:
            items = json.load(f)
    except (OSError, ValueError):
        return 0.0
    from .color_profiles import PROFILE_DIR
    roots = [os.path.abspath(FOLDERS["temp"]) + os.sep, os.path.abspath(PROFILE_DIR) + os.sep]
    freed, keep = 0.0, []
    for p in items:
        ap = os.path.abspath(p)
        if not any(ap.startswith(r) for r in roots):          # only the program's own working folders
            continue
        if ap.startswith(roots[1]) and not ap.endswith(" - scenes"):   # (in profiles: only scene pictures)
            continue
        freed += remove_job_files(p, log=lambda m: None, tries=1)
        if os.path.exists(p):
            keep.append(p)
    try:
        if keep:
            with open(PENDING, "w", encoding="utf-8") as f:
                json.dump(keep, f, indent=1)
        else:
            os.remove(PENDING)
    except OSError:
        pass
    if freed > 0.01:
        log(f"🧹 {freed:.2f} GB of left-over working files deleted")
    return freed


def free_gb(path):
    p = path
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return shutil.disk_usage(p or FOLDERS["temp"]).free / 1024 ** 3
    except OSError:
        return 0.0


def estimate_need_gb(duration_s, final_gb, intermediates=0, hq_mbps=25.0):
    """Temp blocks (~ final size) + high-quality intermediates + safety margin."""
    inter = intermediates * hq_mbps * 1e6 * duration_s / 8 / 1024 ** 3
    return final_gb * 1.1 + inter + 1.0


def check(out_dir, duration_s, final_gb, intermediates=0):
    """Returns None if OK, otherwise a warning text."""
    need_temp = estimate_need_gb(duration_s, final_gb, intermediates) - final_gb
    temp_drive = os.path.splitdrive(os.path.abspath(FOLDERS["temp"]))[0].upper()
    out_drive = os.path.splitdrive(os.path.abspath(out_dir or FOLDERS["output"]))[0].upper()
    ft, fo = free_gb(FOLDERS["temp"]), free_gb(out_dir or FOLDERS["output"])
    problems = []
    if temp_drive == out_drive:
        if ft < need_temp + final_gb:
            problems.append(f"Drive {temp_drive} needs about {need_temp + final_gb:.0f} GB free "
                            f"(temporary files + finished movie) but has {ft:.0f} GB.")
    else:
        if ft < need_temp:
            problems.append(f"Drive {temp_drive} (temporary files) needs about {need_temp:.0f} GB free but has {ft:.0f} GB.")
        if fo < final_gb * 1.05:
            problems.append(f"Drive {out_drive} (finished movie) needs about {final_gb:.0f} GB free but has {fo:.0f} GB.")
    return "\n".join(problems) or None
