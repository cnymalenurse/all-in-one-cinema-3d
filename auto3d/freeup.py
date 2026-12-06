# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Clean-up for the removed 🚀 "free up this PC" feature.

Older versions could pause or close background apps during a job and wrote what they did to
settings/freeup_state.json. That feature (and its pop-up) was removed; this module only puts anything an
older version left paused / closed back (resumed / started again) when the program starts."""
import json
import os
import subprocess
import sys


def _psutil():
    import psutil
    return psutil


def restore(state_file, log=print, starter=None):
    """Resume paused apps and start closed ones again. Safe to call any time (also at program start)."""
    if not os.path.exists(state_file):
        return 0
    try:
        with open(state_file, encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        state = {}
    n = 0
    try:
        ps = _psutil()
    except Exception:
        ps = None
    for e in state.get("paused", []):
        try:
            p = ps.Process(e["pid"])
            if abs(p.create_time() - e["created"]) < 2:      # still the same process
                p.resume()
                n += 1
        except Exception:
            pass
    resumed = sorted({e["app"] for e in state.get("paused", [])})
    if resumed:
        log("  🚀 resumed: " + ", ".join(resumed))
    starter = starter or _start_detached
    running = set()
    if ps is not None:
        for p in ps.process_iter(["name"]):
            running.add((p.info.get("name") or "").lower())
    for e in state.get("closed", []):
        exe = os.path.basename(e["cmd"][0]).lower() if e.get("cmd") else ""
        if exe in running:               # it was started again already (e.g. by the user)
            continue
        try:
            starter(e["cmd"], e.get("cwd"))
            n += 1
            log(f"  🚀 started again: {e['app']}")
        except Exception as ex:      # noqa
            log(f"  🚀 could not start {e['app']} again ({type(ex).__name__}) - start it yourself")
    try:
        os.remove(state_file)
    except OSError:
        pass
    return n


def _start_detached(cmd, cwd=None):
    flags = 0
    if sys.platform == "win32":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
    subprocess.Popen(cmd, cwd=cwd if cwd and os.path.isdir(cwd) else None, creationflags=flags,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     close_fds=True)
