# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Local learning information and portable brain backups."""

import customtkinter as ctk

from .tutorial import ACCENT, BG, CARD, CARD_2, MUTED, TEXT


class BrainWindow(ctk.CTkToplevel):
    def __init__(self, app):
        super().__init__(app)
        from . import brain
        self.app, self.B = app, brain
        self.title("🧠 Learning brain")
        self.geometry("880x680")
        self.configure(fg_color=BG)
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="🧠 Everything the program has learned - in one brain", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=16, pady=(14, 2))
        ctk.CTkLabel(c, wraplength=820, justify="left", text_color=MUTED, text=(
            "Processing history and compatible settings are kept locally and backed up after jobs. "
            "You can save or load a portable brain file yourself. "
            "Learning information is not sent to GitHub or shared online.")).pack(anchor="w", padx=16)
        self.rows = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12)
        self.rows.pack(fill="both", expand=True, padx=16, pady=8)
        self.status = ctk.CTkLabel(c, text="", text_color=MUTED, wraplength=820, justify="left")
        self.status.pack(anchor="w", padx=16)
        b = ctk.CTkFrame(c, fg_color="transparent")
        b.pack(fill="x", padx=16, pady=(6, 14))
        for txt, cmd in (("💾 Save brain file…", self.save), ("📂 Load a brain file…", self.load)):
            ctk.CTkButton(b, text=txt, fg_color=CARD_2, command=cmd).pack(
                side="left", padx=3)
        ctk.CTkButton(b, text="Close", width=90, fg_color=CARD_2, command=self.destroy).pack(side="right")
        self.fill()

    def fill(self):
        for w in list(getattr(self, "_lines", [])):
            try:
                w.destroy()
            except Exception:       # noqa
                pass
        self._lines = []
        rows = self.B.summary()
        for name, what in rows:
            line = ctk.CTkLabel(self.rows, text=f"{name}  -  {what}", text_color=TEXT, justify="left", anchor="w",
                                wraplength=780)
            line.pack(fill="x", padx=8, pady=2)
            self._lines.append(line)
        return rows

    def save(self, path=None):
        if path is None:
            from tkinter import filedialog
            path = filedialog.asksaveasfilename(parent=self, defaultextension=self.B.EXT, initialfile=
                                                "All In One Cinema 3D Deluxe brain" + self.B.EXT,
                                                filetypes=[("Brain", "*" + self.B.EXT)])
        if not path:
            return None
        p = self.B.make(path, log=self.app._log)
        self.status.configure(text=f"💾 Brain saved: {p}")
        return p

    def load(self, path=None):
        from tkinter import filedialog, messagebox
        if path is None:
            path = filedialog.askopenfilename(parent=self, filetypes=[("Brain", "*" + self.B.EXT)])
            if not path or not messagebox.askyesno("Load a brain file", "Put this brain's learning in place? This "
                                                   "PC's brain is saved first, so it can be put back.", parent=self):
                return None
        n = self.B.load(path, log=self.app._log)
        self.status.configure(text=f"📂 {n} learned file(s) loaded.")
        self.fill()
        return n

