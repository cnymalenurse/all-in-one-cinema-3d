# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🖥 This PC's hardware -> safe limits for every part of the program.

Scanned once at start: graphics card and its memory (laptop or desktop), RAM, CPU cores, Windows' virtual memory
(page file) and the temp drive. From that come the limits every tool uses:

  • graphics memory budget - Windows and the screen need some graphics memory too (more on laptops, where the
    card also drives the built-in display), so the AI tools plan with a little less than the card has,
  • pinned memory for fast copies to the card, how many frames may wait in memory, CPU threads (two cores always
    stay free for Windows and the window),
  • 🧠 "park in RAM": with lots of RAM, an AI model that isn't needed right now is moved to RAM instead of being
    thrown away, so its graphics memory is free for the video job and the model is back in seconds later.

Graphics memory -> RAM, what is really possible (and done here):
  1. model CPU offload: big models (the AI photo maker) keep their parts in RAM and only the part that is
     working sits on the card (8 GB cards and smaller),
  2. parking idle models in RAM (above) instead of keeping them on the card,
  3. NVIDIA's own "CUDA - Sysmem Fallback Policy" (NVIDIA Control Panel → Manage 3D settings): when the card's
     memory is full the driver borrows RAM instead of failing - much slower, but no crash. The program checks the
     driver is new enough and explains the setting (it can't be switched on by a program safely).
What is NOT possible: making the card compute out of RAM at full speed - RAM is reached over PCIe, roughly 10-20x
slower than the card's own memory, so it is a safety net, never a speed-up."""
import os
import sys
from dataclasses import dataclass, field


@dataclass
class PCProfile:
    gpu: str = ""
    vram_total: float = 0.0        # GB the card has
    vram_budget: float = 0.0       # GB the AI tools plan with
    laptop: bool = False
    ram_total: float = 0.0
    cores: int = 1                 # logical CPU cores
    page_file: float = 0.0         # GB of page file (virtual memory beyond RAM)
    pin_budget_mb: int = 512
    queue_depth: int = 4
    cpu_threads: int = 1
    park_in_ram: bool = False
    notes: list = field(default_factory=list)

    def describe(self):
        bits = [f"{self.gpu or 'no graphics card'}" + (f" {self.vram_total:.0f} GB" if self.vram_total else "")
                + (" (laptop)" if self.laptop else ""),
                f"{self.ram_total:.0f} GB RAM", f"{self.cores} CPU threads"]
        if self.page_file or sys.platform == "win32":
            bits.append(f"page file {self.page_file:.0f} GB")
        return " · ".join(bits)

    def settings_line(self):
        return (f"AI plans with {self.vram_budget:.1f} GB graphics memory · {self.cpu_threads} CPU threads for "
                f"video work · fast-copy memory {self.pin_budget_mb} MB · {self.queue_depth} frames buffered"
                + (" · idle AI models parked in RAM" if self.park_in_ram else ""))


def _ram_total():
    try:
        import psutil
        return psutil.virtual_memory().total / 1024 ** 3
    except Exception:       # noqa
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 1024 ** 3
        except Exception:       # noqa
            pass
    return 0.0


def _is_laptop(gpu_name):
    if "laptop" in (gpu_name or "").lower() or "mobile" in (gpu_name or "").lower() or "max-q" in (gpu_name or "").lower():
        return True
    try:
        import psutil
        return psutil.sensors_battery() is not None
    except Exception:       # noqa
        return False


def build(gpu, vram_total, ram_total, cores, page_file, laptop):
    """The limits for one PC (pure function - also used by the tests)."""
    p = PCProfile(gpu=gpu, vram_total=round(vram_total, 1), laptop=laptop, ram_total=round(ram_total, 1),
                  cores=max(1, int(cores or 1)), page_file=round(max(page_file, 0.0), 1))
    reserve = 0.0
    if vram_total > 0:
        reserve = 1.0 if laptop else 0.6            # the screen / Windows desktop use some graphics memory
        if vram_total <= 6:
            reserve = min(reserve, 0.5)
    p.vram_budget = round(max(0.0, vram_total - reserve), 1)
    if ram_total >= 48:
        p.pin_budget_mb, p.queue_depth, p.park_in_ram = 2048, 8, True
    elif ram_total >= 24:
        p.pin_budget_mb, p.queue_depth, p.park_in_ram = 1024, 6, True
    elif ram_total >= 12:
        p.pin_budget_mb, p.queue_depth = 512, 4
    else:
        p.pin_budget_mb, p.queue_depth = 256, 2
        p.notes.append("Less than 12 GB RAM: long 4K jobs may be slow - close other programs while converting.")
    p.cpu_threads = max(1, min(12, p.cores - 2))
    if not ram_total or ram_total < 8:
        p.cpu_threads = min(p.cpu_threads, 4)
    if laptop:
        p.notes.append("Laptop: keep it plugged in and on a hard surface - the graphics card slows down when hot.")
    if sys.platform == "win32" and page_file < max(16.0, ram_total * 0.25):
        p.notes.append("Small page file: let Windows manage it (❓ Help → 'virtual memory') for the most stability.")
    if 0 < vram_total <= 8.5:
        p.notes.append("8 GB graphics card: AI Photos and video jobs never run at the same time, big models keep "
                       "their parts in RAM, and NVIDIA's 'CUDA - Sysmem Fallback Policy' lets the driver borrow RAM "
                       "instead of failing (❓ Help → 'graphics memory').")
    return p


_P = {}


def get(refresh=False):
    """This PC's profile (scanned once)."""
    if "p" in _P and not refresh:
        return _P["p"]
    gpu, vram = "", 0.0
    try:
        from .hardware import detect
        hw = detect()
        gpu, vram = hw.name, float(getattr(hw, "vram_total_gb", 0) or hw.vram_gb or 0)
    except Exception:       # noqa
        pass
    ram = _ram_total()
    try:
        from .safety_guard import read_commit
        c = read_commit()
        page = (c[1] - ram) if c and ram else 0.0
    except Exception:       # noqa
        page = 0.0
    p = build(gpu, vram, ram, os.cpu_count() or 1, page, _is_laptop(gpu))
    from .config import FOLDERS
    from .machine_profile import scan_hardware
    snapshot = scan_hardware(
        profile_path=os.path.join(FOLDERS["settings"], "safe_hardware_profile.json"),
        install_dir=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p.cpu_threads = min(p.cpu_threads, snapshot["cpu_threads"])
    try:                                     # ⚡ measured on this PC (Test & tune) - frames buffered for its RAM
        from .pc_tune import tuning
        t = tuning(gpu, vram)
        if t.get("queue_depth"):
            p.queue_depth = int(t["queue_depth"])
    except Exception:       # noqa
        pass
    if snapshot.get("commit_limit_gb") is None or snapshot["commit_limit_gb"] < 12:
        p.queue_depth = min(p.queue_depth, 2)
        p.pin_budget_mb = min(p.pin_budget_mb, 256)
        p.park_in_ram = False
    _P["p"] = p
    apply(p)
    return p


def apply(p):
    """Hand the limits to the parts that use them."""
    try:
        from . import gpu_upload
        gpu_upload.PIN_BUDGET_MB = p.pin_budget_mb
    except Exception:       # noqa
        pass
    try:
        import cv2
        cv2.setNumThreads(p.cpu_threads)
    except Exception:       # noqa
        pass
    try:
        if "torch" in sys.modules:
            import torch
            torch.set_num_threads(p.cpu_threads)
    except Exception:       # noqa
        pass
