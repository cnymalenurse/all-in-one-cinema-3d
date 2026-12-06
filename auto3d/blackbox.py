# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🛩 Black box: if the program ever closes by itself, the next start says why.

  • every log line is written to the session log straight away (not later by the window), so the last lines
    before a sudden stop are never lost,
  • Python's fault handler writes the exact place of a hard crash (graphics driver, memory) to logs\\fault-….txt,
  • every 30 seconds while a job runs, a health line (free RAM, free virtual memory, graphics-card memory and
    temperature) goes into the session log,
  • a "running" note is kept while the program is open; when the program starts and finds the note of a run that
    did not close normally, it shows what was happening last and the most likely reason.
"""
import faulthandler
import json
import os
import sys
import threading
import time

_LOCK = threading.Lock()
_STATE = {"log": None, "fault": None, "flag": None}


def _logs():
    from .config import FOLDERS
    os.makedirs(FOLDERS["logs"], exist_ok=True)
    return FOLDERS["logs"]


def write(line, path=None):
    """Append one line to the session log right now (thread-safe)."""
    path = path or _STATE["log"]
    if not path:
        return
    with _LOCK:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line if line.endswith("\n") else line + "\n")
        except OSError:
            pass


def start(log_file):
    """Called once when the window opens. Returns the report of an earlier run that closed by itself, or None."""
    _STATE["log"] = log_file
    logs = _logs()
    flag = os.path.join(logs, "running.json")
    report = previous_report(flag)
    try:
        fp = os.path.join(logs, time.strftime("fault-%Y-%m-%d_%H-%M-%S.txt"))
        f = open(fp, "w", encoding="utf-8")
        faulthandler.enable(file=f, all_threads=True)
        _STATE["fault"] = (fp, f)
    except Exception:       # noqa
        _STATE["fault"] = None
    try:
        with open(flag, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "started": time.time(), "log": log_file,
                       "fault": _STATE["fault"][0] if _STATE["fault"] else ""}, f)
        _STATE["flag"] = flag
    except OSError:
        pass
    return report


def clean_exit():
    """The program closes normally: no report next time; an empty fault file is removed."""
    if _STATE["flag"]:
        try:
            os.remove(_STATE["flag"])
        except OSError:
            pass
    if _STATE["fault"]:
        fp, f = _STATE["fault"]
        try:
            faulthandler.disable()
            f.close()
            if os.path.getsize(fp) == 0:
                os.remove(fp)
        except Exception:       # noqa
            pass


def _alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower()
    except Exception:       # noqa
        return False


def _tail(path, n=14):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [l.rstrip() for l in f.readlines()[-n:]]
    except OSError:
        return []


def previous_report(flag):
    """{"lines": last log lines, "fault": crash text, "why": likely reason} of a run that did not close normally."""
    if not os.path.exists(flag):
        return None
    try:
        with open(flag, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:       # noqa
        d = {}
    try:
        os.remove(flag)
    except OSError:
        pass
    if d.get("pid") and d["pid"] != os.getpid() and _alive(d["pid"]):
        return None                                     # that run is still open (a second window)
    lines = _tail(d.get("log", ""))
    fault = ""
    if d.get("fault") and os.path.exists(d["fault"]):
        fault = "".join(open(d["fault"], encoding="utf-8", errors="replace").readlines()[:40]).strip()
    return {"lines": lines, "fault": fault, "why": likely_reason(lines, fault), "log": d.get("log", "")}


def likely_reason(lines, fault):
    import re
    text = "\n".join(lines).lower() + "\n" + (fault or "").lower()
    health = [l for l in lines if "🩺" in l]
    last = health[-1].lower() if health else ""
    vm = re.search(r"free virtual memory ([0-9.]+) /", last)
    ram = re.search(r"ram ([0-9.]+) gb free", last)
    gpu = re.search(r"graphics card memory ([0-9.]+) / ([0-9.]+) gb", last)
    if (vm and float(vm.group(1)) < 2.0) or (ram and float(ram.group(1)) < 0.8):
        return ("Windows ran out of memory (RAM + virtual memory / page file). Let Windows manage the page file "
                "size (❓ Help → 'virtual memory') and close other programs before long jobs.")
    if (gpu and float(gpu.group(2)) - float(gpu.group(1)) < 0.4) or "cuda" in text or "cudnn" in text:
        return ("The graphics card ran out of memory or its driver restarted. Keep the NVIDIA driver up to date; "
                "the program no longer runs AI Photos and video jobs at the same time.")
    if "access violation" in text or "segmentation" in text:
        return "A crash inside an AI library (details below). Please send this file so it can be fixed."
    if "realvis" in text or "ai photo" in text or "learning" in text:
        return ("It closed while AI photos were being made / learned at the same time as other work. On an 8 GB "
                "graphics card that is too much - the program now never runs them together.")
    return ("Windows closed it suddenly without an error. Common reasons: out of memory, a graphics driver reset, "
            "or the PC going to sleep. The health lines below show the memory just before.")


# ------------------------------------------------------------------ health lines while a job runs
def health():
    """'🩺 RAM 5.2 GB free · virtual memory 9.8 / 40.0 GB free · graphics card 3.1 / 8.0 GB used · 71 °C'."""
    bits = []
    try:
        from .safety_guard import read_commit, read_ram
        r = read_ram()
        if r is not None:
            bits.append(f"RAM {r:.1f} GB free")
        c = read_commit()
        if c:
            bits.append(f"free virtual memory {c[0]:.1f} / {c[1]:.1f} GB")
    except Exception:       # noqa
        pass
    try:
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                free, total = torch.cuda.mem_get_info()
                bits.append(f"graphics card memory {(total - free) / 1024 ** 3:.1f} / {total / 1024 ** 3:.1f} GB used")
    except Exception:       # noqa
        pass
    try:
        from .safety_guard import GUARD
        t = getattr(GUARD, "last_temp", None)
        if t:
            bits.append(f"{t:.0f} °C")
    except Exception:       # noqa
        pass
    return "🩺 " + " · ".join(bits) if bits else ""
