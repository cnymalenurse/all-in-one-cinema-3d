# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺 Before you start - one look at everything that can spoil a long job, with a one-click fix for each.
Shown when ▶ Start is pressed on any tab, ONLY when something is wrong:
  • a laptop on battery (a film takes hours - plug it in);
  • the NVIDIA driver too old for the AI engine;
  • Windows' virtual memory switched off / too small;
  • a video that can't be read;
  • less than 15 GB free on the drive the work files go to.
(Free space for the finished file and other programs on the graphics card are checked as before.)"""
import os
import shutil

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT

MIN_WORK_GB = 15.0


def checks(paths, power=None, driver_note=None, pagefile=None, probe=None, work_free_gb=None):
    """[dict(key, text, fix)] - what is wrong right now (fix: a key for fixes.run, or None)."""
    out = []
    try:
        if power is None:
            from .safety_guard import read_power
            power = read_power()
        if power and power.get("battery"):
            out.append(dict(key="battery", fix=None, text=f"🔋 The laptop runs on battery ({power.get('percent', '?')} "
                            "%) - a film takes hours: plug in the charger (on battery the program also pauses at "
                            "20 %)."))
    except Exception:       # noqa
        pass
    try:
        note = driver_note if driver_note is not None else __import__(
            "auto3d.speedups", fromlist=["driver_note"]).driver_note()
        if note:
            out.append(dict(key="driver", fix="driver", text=note))
    except Exception:       # noqa
        pass
    try:
        if pagefile is None:
            from .pagefile import assess
            pagefile = assess()
        problem, text = pagefile
        if problem in ("off", "small"):
            out.append(dict(key="virtual_memory", fix="virtual_memory", text="🧠 " + text))
    except Exception:       # noqa
        pass
    if probe is None:
        from .ffmpeg_io import probe
    for p in paths:
        try:
            probe(p)
        except Exception:       # noqa
            out.append(dict(key="damaged", fix="damaged", video=p,
                            text=f"🎬 {os.path.basename(p)} can't be read - it may be damaged or still downloading."))
    try:
        if work_free_gb is None:
            from .config import FOLDERS
            work_free_gb = shutil.disk_usage(FOLDERS["temp"]).free / 1024 ** 3
        if work_free_gb < MIN_WORK_GB:
            out.append(dict(key="disk", fix="disk", text=f"💾 Only {work_free_gb:.0f} GB free on the drive for the "
                            f"work files - a film needs about {MIN_WORK_GB:.0f} GB while it is processed."))
    except Exception:       # noqa
        pass
    return out


def ask(app, issues, on_start):
    """The window (only when there are issues). on_start() runs the job ('▶ Start anyway')."""
    if not issues:
        on_start()
        return None
    return Preflight(app, issues, on_start)


class Preflight(ctk.CTkToplevel):
    def __init__(self, app, issues, on_start):
        super().__init__(app)
        from . import fixes
        self.on_start = on_start
        self.title("🩺 Before you start")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
            self.attributes("-topmost", True)
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        c.pack(fill="both", expand=True, padx=16, pady=16)
        ctk.CTkLabel(c, text="🩺 Before you start", text_color=TEXT, font=ctk.CTkFont(size=20, weight="bold")).pack(
            anchor="w", padx=20, pady=(16, 2))
        ctk.CTkLabel(c, text=f"{len(issues)} thing(s) could spoil this job:", text_color=MUTED).pack(anchor="w",
                                                                                                      padx=20)
        for it in issues:
            r = ctk.CTkFrame(c, fg_color=CARD_2, corner_radius=10)
            r.pack(fill="x", padx=18, pady=4)
            ctk.CTkLabel(r, text=it["text"], text_color=TEXT, wraplength=560, justify="left").pack(anchor="w", padx=10,
                                                                                                   pady=(8, 2))
            note = ctk.CTkLabel(r, text="", text_color="#22c55e", wraplength=560, justify="left")
            if it.get("fix"):
                ctk.CTkButton(r, text=f"🛠 {fixes.label(it['fix'])}", height=28, fg_color=ACCENT,
                              command=lambda it=it, n=note: (n.configure(text=fixes.run(it["fix"], app,
                                                                                         it.get("video", ""))),
                                                             n.pack(anchor="w", padx=10, pady=(0, 6)))).pack(
                    anchor="w", padx=10, pady=(0, 8))
        b = ctk.CTkFrame(c, fg_color="transparent")
        b.pack(fill="x", padx=18, pady=(10, 16))
        ctk.CTkButton(b, text="▶ Start anyway", width=150, height=40, fg_color=ACCENT,
                      command=self._go).pack(side="right")
        ctk.CTkButton(b, text="Cancel", width=100, height=40, fg_color=CARD_2, hover_color=BORDER,
                      command=self.destroy).pack(side="right", padx=8)

    def _go(self):
        self.destroy()
        self.on_start()
