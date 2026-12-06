# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚡ Safe speed-ups that only avoid wasted work - nothing here can overload or crash the PC.

1. Saved video analysis: 🔍 the analysis of each video (resolution, grain, black & white, shake, sound …) is kept
   in settings\\analysis_cache.json, so adding the same video again - also after a restart - needs no new
   analysis (a changed or replaced file is analysed again: the key includes its size and date).
2. Fastest drive for temporary files: once, the drives of this PC are measured (a 256 MB test file, written and
   deleted) and the work folder goes to the fastest internal drive with enough free space - only when you have not
   chosen one yourself and no stopped job is waiting to be resumed.
3. Graphics driver check: an NVIDIA driver older than the CUDA version of this program's PyTorch makes the AI
   slower or fail - it is checked at start and you are told if an update helps (nothing is installed)."""
import json
import os
import sys
import threading
import time

from .config import FOLDERS

# ------------------------------------------------------------------ 1. saved analysis
CACHE_FILE = os.path.join(FOLDERS["settings"], "analysis_cache.json")
CACHE_VERSION = 1
MAX_ENTRIES = 500
_LOCK = threading.Lock()
_DISK = {}


def _key(path):
    try:
        return f"{os.path.abspath(path).lower()}|{os.path.getsize(path)}|{int(os.path.getmtime(path))}"
    except OSError:
        return None


def _load():
    if not _DISK:
        try:
            with open(CACHE_FILE, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("v") == CACHE_VERSION and isinstance(d.get("items"), dict):
                _DISK.update(d["items"])
        except (OSError, ValueError):
            pass
        _DISK.setdefault("_loaded", True)
    return _DISK


def _plain(x):
    """Numbers from numpy etc. -> plain JSON values."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "item"):
        try:
            return x.item()
        except Exception:       # noqa
            pass
    if isinstance(x, float) and x != x:      # NaN
        return None
    return x


def cached(path):
    k = _key(path)
    if not k:
        return None
    with _LOCK:
        a = _load().get(k)
    return dict(a["a"]) if isinstance(a, dict) and "a" in a else None


def remember(path, a):
    k = _key(path)
    if not k:
        return
    with _LOCK:
        d = _load()
        d[k] = {"a": _plain(a), "t": time.time()}
        items = [(kk, vv) for kk, vv in d.items() if kk != "_loaded"]
        if len(items) > MAX_ENTRIES:                       # oldest analyses go first
            items.sort(key=lambda kv: kv[1].get("t", 0))
            for kk, _ in items[:len(items) - MAX_ENTRIES]:
                d.pop(kk, None)
        try:
            os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
            tmp = CACHE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"v": CACHE_VERSION, "items": {kk: vv for kk, vv in d.items() if kk != "_loaded"}}, f)
            os.replace(tmp, CACHE_FILE)
        except OSError:
            pass


# ------------------------------------------------------------------ 2. fastest drive
TEST_MB = 256
MIN_FREE_GB = 60


def fixed_drives():
    """Internal (fixed) drives of this PC: ['C:\\\\', 'D:\\\\', …] (Windows); [] elsewhere."""
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        import string
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        out = []
        for i, letter in enumerate(string.ascii_uppercase):
            if mask & (1 << i):
                root = f"{letter}:\\"
                if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)) == 3:   # DRIVE_FIXED
                    out.append(root)
        return out
    except Exception:       # noqa
        return []


def write_speed(folder, mb=TEST_MB):
    """MB/s for writing (and flushing to the disk) a test file in `folder`; the file is deleted again."""
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, "_speedtest.tmp")
    block = os.urandom(4 * 1024 * 1024)
    try:
        t0 = time.perf_counter()
        with open(p, "wb", buffering=0) as f:
            for _ in range(max(1, mb // 4)):
                f.write(block)
            os.fsync(f.fileno())
        dt = time.perf_counter() - t0
        return mb / max(dt, 1e-6)
    finally:
        try:
            os.remove(p)
        except OSError:
            pass


def _drive(p):
    import re
    m = re.match(r"^([A-Za-z]:)", str(p))
    return (m.group(1).upper() + "\\") if m else ""


def pick_work_drive(current, drives=None, speed=write_speed, free=None, log=print):
    """-> (folder on the fastest suitable drive, {drive: MB/s}) or (None, speeds) when the current one is fine."""
    import shutil
    drives = fixed_drives() if drives is None else drives
    free = free or (lambda d: shutil.disk_usage(d).free / 1024 ** 3)
    speeds = {}
    for d in drives:
        try:
            if free(d) < MIN_FREE_GB:
                continue
            target = current if _drive(current) == d.upper() else os.path.join(d, "AllInOneCinema3DDeluxe_work")
            speeds[d] = (speed(target), target)
        except Exception:       # noqa  (no rights on that drive …)
            continue
    if not speeds:
        return None, {}
    cur_drive = _drive(current)
    best = max(speeds, key=lambda d: speeds[d][0])
    cur = speeds.get(cur_drive, (0.0, current))[0]
    rates = {d: round(v[0]) for d, v in speeds.items()}
    if best.upper() != cur_drive and speeds[best][0] > max(cur, 1.0) * 1.3:      # clearly faster (+30 %)
        return speeds[best][1], rates
    return None, rates


# ------------------------------------------------------------------ 3. graphics driver
# lowest Windows NVIDIA driver that can run each CUDA major version (CUDA minor-version compatibility):
# below these the AI falls back to the much slower processor or fails to start
MIN_DRIVER = {"11": 452.39, "12": 528.33, "13": 580.65}


def driver_version():
    import shutil
    import subprocess
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe"
                                         if os.path.exists(r"C:\Windows\System32\nvidia-smi.exe") else None)
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=5, creationflags=0x08000000 if sys.platform == "win32" else 0)
        return float(r.stdout.strip().splitlines()[0].strip())
    except Exception:       # noqa
        return None


def driver_note(driver=None, cuda=None):
    """Plain-English advice, or None when the driver is fine / unknown."""
    if driver is None:
        driver = driver_version()
    if cuda is None:
        try:
            import torch
            cuda = torch.version.cuda
        except Exception:       # noqa
            cuda = None
    if not driver or not cuda:
        return None
    need = MIN_DRIVER.get(str(cuda).split(".")[0])
    if need and driver < need:
        return (f"⚡ Your NVIDIA graphics driver ({driver:.2f}) is too old for this program's AI engine "
                f"(CUDA {cuda} needs {need:.2f} or newer) - the AI can't use the graphics card fully and runs much "
                "slower. Update it with the NVIDIA app or from nvidia.com → Drivers (this program installs "
                "nothing itself).")
    return None
