# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺 Self-test window."""
import os
import queue
import sys
import threading

import customtkinter as ctk

from .config import APP_NAME
from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT

BAD = "#ef4444"

COLORS = {"PASS": GOOD, "FALLBACK": "#f59e0b", "FAIL": BAD, "SKIP": MUTED}
ICONS = {"PASS": "✓", "FALLBACK": "⚠", "FAIL": "✕", "SKIP": "–"}


class SelfTestWindow(ctk.CTkToplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title(f"{APP_NAME} – Self-test")
        self.geometry("860x620")
        self.configure(fg_color=BG)
        self.transient(app)
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        top = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        top.pack(fill="x", padx=16, pady=(16, 8))
        ctk.CTkLabel(top, text="🩺  Test my install", text_color=TEXT,
                     font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w", padx=18, pady=(14, 2))
        ctk.CTkLabel(top, text="Makes a 4-second sample clip and runs every tool and AI model on it: 3D, "
                               "colorize, restore, stabilize, upscale and RIFE. ✓ = works at full speed, "
                               "⚠ = works but used a slower backup, ✕ = broken. Takes about 3-10 minutes "
                               "(first run longer while models download).",
                     text_color=MUTED, wraplength=800, justify="left").pack(anchor="w", padx=18, pady=(0, 10))
        b = ctk.CTkFrame(top, fg_color="transparent")
        b.pack(fill="x", padx=18, pady=(0, 14))
        self.full_var = ctk.BooleanVar(value=True)
        self.run_btn = ctk.CTkButton(b, text="▶  Run self-test", height=38, fg_color=ACCENT, command=self.start)
        self.run_btn.pack(side="left")
        ctk.CTkCheckBox(b, text="Full test (all models)", variable=self.full_var).pack(side="left", padx=12)
        self.copy_btn = ctk.CTkButton(b, text="📋 Copy report", height=38, fg_color=CARD_2, hover_color=BORDER,
                                      state="disabled", command=self.copy)
        self.copy_btn.pack(side="right")
        self.open_btn = ctk.CTkButton(b, text="📄 Open report", height=38, fg_color=CARD_2, hover_color=BORDER,
                                      state="disabled", command=self.open_report)
        self.open_btn.pack(side="right", padx=8)
        self.list = ctk.CTkScrollableFrame(self, fg_color=CARD, corner_radius=14)
        self.list.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        self.status = ctk.CTkLabel(self, text="", text_color=MUTED)
        self.status.pack(anchor="w", padx=22, pady=(0, 12))
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(100, self._poll)
        self.after(150, self.lift)

    def start(self):
        busy = self.app.busy_tool() if hasattr(self.app, "busy_tool") else None
        if busy:
            self.status.configure(text=f"{busy} is running - wait for it to finish first.", text_color=BAD)
            return
        for w in self.list.winfo_children():
            w.destroy()
        self.run_btn.configure(state="disabled", text="Testing…")
        self.status.configure(text="Running… you can keep watching here.", text_color=MUTED)
        self.stop.clear()
        from .selftest import SelfTest
        t = SelfTest(log=lambda m: self.q.put(("log", m)), on_result=lambda r: self.q.put(("res", r)),
                     stop=self.stop, full=bool(self.full_var.get()))
        self.test = t
        self.worker = threading.Thread(target=lambda: self.q.put(("done", t.run())), daemon=True)
        self.worker.start()

    def _row(self, r):
        f = ctk.CTkFrame(self.list, fg_color=CARD_2, corner_radius=10)
        f.pack(fill="x", padx=6, pady=4)
        ctk.CTkLabel(f, text=ICONS[r.status], text_color=COLORS[r.status], width=30,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side="left", padx=(10, 4), pady=8)
        box = ctk.CTkFrame(f, fg_color="transparent")
        box.pack(side="left", fill="x", expand=True, pady=6)
        sp = f"   ·   {r.fps:.1f} fps" if r.fps else ""
        ctk.CTkLabel(box, text=r.name + sp, text_color=TEXT, anchor="w",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(box, text=r.detail, text_color=MUTED, anchor="w", wraplength=700,
                     justify="left", font=ctk.CTkFont(size=11)).pack(anchor="w")

    def _poll(self):
        try:
            while True:
                kind, d = self.q.get_nowait()
                if kind == "res":
                    self._row(d)
                elif kind == "log":
                    self.status.configure(text=str(d)[:140])
                elif kind == "done":
                    self.run_btn.configure(state="normal", text="▶  Run again")
                    self.open_btn.configure(state="normal")
                    self.copy_btn.configure(state="normal")
                    res = self.test.results
                    bad = sum(r.status == "FAIL" for r in res)
                    slow = sum(r.status == "FALLBACK" for r in res)
                    msg = ("✓ Everything works at full speed." if not bad and not slow else
                           f"{bad} broken, {slow} using a slower backup - send the report for a fix.")
                    self.status.configure(text=msg + f"   Report: {d}", text_color=GOOD if not bad else BAD)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(150, self._poll)

    def open_report(self):
        p = getattr(self.test, "report_path", None)
        if p and sys.platform == "win32":
            os.startfile(p)

    def copy(self):
        self.clipboard_clear()
        self.clipboard_append(getattr(self.test, "report_text", ""))
        self.status.configure(text="Report copied - paste it into the chat.", text_color=GOOD)

    def _close(self):
        self.stop.set()
        self.destroy()
