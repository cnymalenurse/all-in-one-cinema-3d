# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚡ High-performance power plan + stay awake + "Above normal" priority while a job runs (Windows).

* Switches Windows to the "Ultimate Performance" power plan if this PC has it, otherwise "High performance",
  so the processor isn't slowed down to save power during long renders. Your own plan is put back when the
  job ends, when the program closes, and - after a crash or power cut - the next time the program starts
  (the plan to go back to is written to settings/power_state.json).
* Keeps the PC from going to sleep while the job runs (the screen may still turn off).
* Nothing is installed or created: only plans Windows already has are used. If neither exists (some laptops
  with "Modern Standby" hide them), only the stay-awake part is used.
"""
import json
import os
import re
import subprocess
import sys

ULTIMATE = "e9a42b02-d5df-448d-aa00-03f14749eb61"
HIGH = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
NAMES = {ULTIMATE: "Ultimate Performance", HIGH: "High performance"}
_GUID = re.compile(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})")
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def _powercfg(*args):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    r = subprocess.run(["powercfg", *args], capture_output=True, text=True, creationflags=flags, timeout=20)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def active():
    code, out = _powercfg("/getactivescheme")
    m = _GUID.search(out) if code == 0 else None
    return m.group(1).lower() if m else None


def available():
    code, out = _powercfg("/list")
    return {g.lower() for g in _GUID.findall(out)} if code == 0 else set()


def best_plan():
    have = available()
    for g in (ULTIMATE, HIGH):
        if g in have:
            return g
    return None


def _awake(on):
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:
        return False


def priority(on, log=print):
    """This program and the ffmpeg it starts run with "Above normal" priority during a job, so other apps
    don't slow the job down (not "High" - Windows itself and the mouse/keyboard stay responsive)."""
    try:
        from . import ffmpeg_io as fio
        fio.BOOST = bool(on)
    except Exception:
        pass
    if sys.platform != "win32":
        return False
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS if on else psutil.NORMAL_PRIORITY_CLASS)
        if on:
            log("  ⚡ program priority: Above normal while processing")
        return True
    except Exception:
        return False


def boost(state_file, log=print):
    """Switch to the fastest plan and keep the PC awake. Returns True if anything changed."""
    if sys.platform != "win32":
        return False
    priority(True, log)
    awake = _awake(True)
    try:
        before, plan = active(), best_plan()
    except Exception as e:      # noqa
        log(f"  ⚡ power plan not changed ({type(e).__name__})")
        return awake
    if plan and before and plan != before:
        code, out = _powercfg("/setactive", plan)
        if code == 0:
            try:
                os.makedirs(os.path.dirname(state_file), exist_ok=True)
                with open(state_file, "w", encoding="utf-8") as f:
                    json.dump({"previous": before}, f)
            except OSError:
                pass
            log(f"  ⚡ Windows power plan: {NAMES[plan]} while processing (yours comes back afterwards); "
                "the PC won't go to sleep during the job")
            return True
        log(f"  ⚡ could not switch the power plan ({out.strip()[:80]})")
    elif plan is None:
        log("  ⚡ this PC has no High-performance power plan - only keeping it awake during the job")
    else:
        log("  ⚡ already on the high-performance power plan; the PC won't go to sleep during the job")
    return awake


def restore(state_file, log=print):
    """Put the user's own plan back and allow sleep again. Safe to call any time."""
    if sys.platform != "win32":
        return False
    priority(False)
    _awake(False)
    if not os.path.exists(state_file):
        return False
    try:
        with open(state_file, encoding="utf-8") as f:
            prev = json.load(f).get("previous")
    except Exception:
        prev = None
    ok = False
    if prev:
        code, _ = _powercfg("/setactive", prev)
        ok = code == 0
        if ok:
            log("  ⚡ your own Windows power plan is back")
    try:
        os.remove(state_file)
    except OSError:
        pass
    return ok
