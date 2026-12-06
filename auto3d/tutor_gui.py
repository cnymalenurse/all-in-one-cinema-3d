# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎓 ☰ Tools → Colour tutor: what Claude Colorizer AI has taught each colour engine (switch on / off, teach now)."""
import threading

import customtkinter as ctk

from .tutorial import ACCENT, BG, CARD, CARD_2, MUTED, TEXT


class TutorWindow(ctk.CTkToplevel):
    def __init__(self, app):
        super().__init__(app)
        from . import engine_tutor as ET
        self.app, self.ET = app, ET
        self.title("🎓 Colour tutor")
        self.geometry("760x560")
        self.configure(fg_color=BG)
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="🎓 Claude Colorizer AI teaches the other colour engines", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=16, pady=(14, 2))
        ctk.CTkLabel(c, wraplength=700, justify="left", text_color=MUTED, text=(
            "After every film you approve, each colour engine colours that film's good frames in black & white and "
            "learns how its colours differ from the approved ones. Its correction is switched on only when it makes "
            "its colours clearly closer to the approved ones on test pictures it never learned from - and it is "
            "used everywhere: when you pick that engine, and inside Claude Colorizer AI. Only colour changes, never "
            "the detail.")).pack(anchor="w", padx=16)
        self.use = ctk.BooleanVar(value=ET.settings()["use"])
        ctk.CTkSwitch(c, text="Use what the engines were taught", variable=self.use, progress_color=ACCENT,
                      command=lambda: ET.set_use(bool(self.use.get()))).pack(anchor="w", padx=16, pady=8)
        self.rows = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12)
        self.rows.pack(fill="both", expand=True, padx=16, pady=4)
        self.status = ctk.CTkLabel(c, text="", text_color=MUTED)
        self.status.pack(anchor="w", padx=16)
        b = ctk.CTkFrame(c, fg_color="transparent")
        b.pack(fill="x", padx=16, pady=(6, 14))
        ctk.CTkButton(b, text="▶ Teach now", width=140, fg_color=ACCENT, command=self.teach).pack(side="left")
        ctk.CTkButton(b, text="↺ Start again", width=130, fg_color=CARD_2, command=self.reset).pack(side="left",
                                                                                                    padx=8)
        ctk.CTkButton(b, text="Close", width=100, fg_color=CARD_2, command=self.destroy).pack(side="right")
        self.fill()

    def fill(self):
        for w in list(getattr(self, "_lines", [])):
            try:
                w.destroy()
            except Exception:       # noqa
                pass
        self._lines = []
        rows = self.ET.summary() or [("No colour engines installed", "")]
        for name, what in rows:
            line = ctk.CTkLabel(self.rows, text=f"• {name}\n     {what}", text_color=TEXT, justify="left",
                                anchor="w")
            line.pack(fill="x", padx=8, pady=3)
            self._lines.append(line)
        pend = self.ET.pending()
        self.status.configure(text=(f"{sum(pend.values())} new lesson(s) waiting - taught when the PC is free."
                                    if pend else "Every engine has learned every lesson so far."))
        return rows

    def teach(self):
        if self.app.busy_tool():
            self.status.configure(text="The PC is busy with a job - the tutor carries on by itself when it is done.")
            return None

        def work():
            self.ET.learn(log=self.app._log, busy=lambda: bool(self.app.busy_tool()))
            self.after(0, self.fill)
        self.status.configure(text="🎓 Teaching… (it runs in the background - you can close this window)")
        self._thread = threading.Thread(target=work, daemon=True, name="colour-tutor-now")
        self._thread.start()
        return self._thread

    def reset(self):
        from tkinter import messagebox
        if messagebox.askyesno("Start again", "Forget what every colour engine was taught? It learns again from "
                                              "the next lessons.", parent=self):
            self.ET.forget()
            self.fill()
