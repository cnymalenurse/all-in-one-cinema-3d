# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📊 Statistics - every job this PC did: how long it took, how fast (seconds of film per second), which model,
success or not - per tab, the fastest models on this PC and the last jobs. ☰ Tools → 📊 Statistics."""
import json
import os
import time

import customtkinter as ctk

from .tutorial import BG, BORDER, CARD, CARD_2, MUTED, TEXT

KEEP = 2000


def _file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "job_stats.jsonl")


def record(tab, source, seconds, ok=True, settings=None, output="", film_s=None):
    """One finished (or failed) job."""
    try:
        if film_s is None and source and os.path.exists(source):
            from . import ffmpeg_io as fio
            film_s = float(fio.probe(source).duration or 0)
        model = getattr(settings, "model", "") if settings is not None else ""
        e = {"t": time.time(), "tab": tab, "film": os.path.basename(str(source)), "seconds": round(float(seconds), 1),
             "film_s": round(float(film_s or 0), 1), "ok": bool(ok), "model": str(model or "")[:60],
             "out": os.path.basename(str(output or ""))}
        p = _file()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(e) + "\n")
        _trim()
    except Exception:       # noqa  (statistics never disturb a job)
        pass


def _trim():
    p = _file()
    try:
        with open(p, encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) > KEEP * 1.2:
            with open(p, "w", encoding="utf-8") as f:
                f.writelines(lines[-KEEP:])
    except OSError:
        pass


def load():
    try:
        with open(_file(), encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except Exception:       # noqa
        return []


def summary(items=None):
    """{tab: dict(jobs, ok, hours, film_hours, speed)} and [(model, speed)] fastest first."""
    items = load() if items is None else items
    tabs, models = {}, {}
    for e in items:
        t = tabs.setdefault(e["tab"], {"jobs": 0, "ok": 0, "seconds": 0.0, "film_s": 0.0})
        t["jobs"] += 1
        t["ok"] += e["ok"]
        if e["ok"]:
            t["seconds"] += e["seconds"]
            t["film_s"] += e["film_s"]
            if e.get("model") and e["film_s"] > 0 and e["seconds"] > 0:
                m = models.setdefault((e["tab"], e["model"]), [0.0, 0.0])
                m[0] += e["film_s"]
                m[1] += e["seconds"]
    for t in tabs.values():
        t["speed"] = t["film_s"] / t["seconds"] if t["seconds"] else 0.0
    fast = sorted(((f"{k[1]} ({k[0]})", v[0] / v[1]) for k, v in models.items()), key=lambda x: -x[1])
    return tabs, fast


class StatsWindow(ctk.CTkToplevel):
    def __init__(self, app, items=None):
        super().__init__(app)
        from .sysprofile import get as pc
        from .timefmt import dhms
        items = load() if items is None else items
        tabs, fast = summary(items)
        self.title("📊 Statistics")
        self.geometry("820x640")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
        except Exception:
            pass
        c = ctk.CTkScrollableFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="📊 Statistics", text_color=TEXT, font=ctk.CTkFont(size=19, weight="bold")).pack(
            anchor="w", padx=12, pady=(10, 2))
        try:
            ctk.CTkLabel(c, text="🖥 " + pc().describe() + "\n" + pc().settings_line(), text_color=MUTED, wraplength=740, justify="left").pack(
                anchor="w", padx=12)
        except Exception:       # noqa
            pass
        self.lines = []

        def line(t, color=TEXT, bold=False):
            self.lines.append(t)
            ctk.CTkLabel(c, text=t, text_color=color, anchor="w", justify="left", wraplength=760,
                         font=ctk.CTkFont(size=13, weight="bold" if bold else "normal")).pack(anchor="w", padx=12,
                                                                                               pady=1)
        line("Per tab", bold=True)
        if not tabs:
            line("No jobs yet.", MUTED)
        for tab, t in sorted(tabs.items()):
            line(f"  {tab}: {t['jobs']} job(s), {t['ok']} finished · ⏱ {dhms(t['seconds'])} for {dhms(t['film_s'])} of "
                 f"film · {t['speed']:.2f} s of film per second")
        line("Fastest models on this PC", bold=True)
        for name, sp in fast[:8] or [("–", 0)]:
            line(f"  {name}: {sp:.2f} s of film per second" if sp else "  (after the first jobs)", MUTED)
        line("Last jobs", bold=True)
        for e in list(reversed(items))[:25]:
            line(f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(e['t']))}  {'✓' if e['ok'] else '✕'}  {e['tab']} · "
                 f"{e['film']} · ⏱ {dhms(e['seconds'])}" + (f" · {e['model']}" if e.get("model") else ""),
                 TEXT if e["ok"] else "#ef4444")
        ctk.CTkButton(c, text="Close", width=100, fg_color=CARD_2, hover_color=BORDER, command=self.destroy).pack(
            anchor="e", padx=12, pady=10)
