# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎬 Per-scene settings window: parts of a film with their own 📋 recipe (scene_recipes.py)."""
import os
import threading

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT


def fmt(t):
    t = int(round(float(t)))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def parse(txt):
    """'1:02:03' / '62:03' / '3723' -> seconds"""
    parts = [float(p) for p in str(txt).strip().split(":") if p.strip() != ""]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


class SceneRecipes(ctk.CTkToplevel):
    def __init__(self, app, tab, video, scan=None):
        super().__init__(app)
        from . import recipes as R
        from . import scene_recipes as SR
        self.tab, self.video, self.SR = tab, video, SR
        self.names = [r["name"] for r in R.listing(tab)]
        self._scan = scan
        self.title(f"🎬 Per-scene settings - {os.path.basename(video)}")
        self.geometry("760x600")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text=f"🎬 Per-scene settings - {os.path.basename(video)}", text_color=TEXT,
                     font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=16, pady=(14, 2))
        ctk.CTkLabel(c, wraplength=700, justify="left", text_color=MUTED, text=(
            "Parts of the film made with another 📋 recipe of this tab. The film is made with the tab's settings as "
            "always; each part below is then made again with its recipe and put back in its place. Times as "
            "hours:minutes:seconds." + ("" if self.names else "  ⚠ Save a recipe first (📋)."))).pack(
            anchor="w", padx=16)
        self.box = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12)
        self.box.pack(fill="both", expand=True, padx=16, pady=10)
        b = ctk.CTkFrame(c, fg_color="transparent")
        b.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(b, text="＋ Add a part", width=120, fg_color=CARD_2, hover_color=BORDER,
                      command=lambda: self.add_row(0, 60, self.names[0] if self.names else "")).pack(side="left")
        ctk.CTkButton(b, text="🔍 Fill in the film's scenes", width=190, fg_color=CARD_2, hover_color=BORDER,
                      command=self.fill_scenes).pack(side="left", padx=8)
        self.status = ctk.CTkLabel(b, text="", text_color=MUTED)
        self.status.pack(side="left", padx=6)
        ctk.CTkButton(b, text="✓ Save", width=110, fg_color=ACCENT, command=self.save).pack(side="right")
        self.rows = []
        for a, bb, r in SR.load(video):
            self.add_row(a, bb, r)

    def add_row(self, a, b, recipe):
        row = ctk.CTkFrame(self.box, fg_color=CARD, corner_radius=8)
        row.pack(fill="x", pady=3)
        e1 = ctk.CTkEntry(row, width=90)
        e1.insert(0, fmt(a))
        e1.pack(side="left", padx=6, pady=6)
        ctk.CTkLabel(row, text="to", text_color=MUTED).pack(side="left")
        e2 = ctk.CTkEntry(row, width=90)
        e2.insert(0, fmt(b))
        e2.pack(side="left", padx=6)
        m = ctk.CTkOptionMenu(row, values=["— (the tab's settings)"] + self.names, width=260, fg_color=CARD_2,
                              button_color=BORDER)
        m.set(recipe if recipe in self.names else "— (the tab's settings)")
        m.pack(side="left", padx=6)
        it = (row, e1, e2, m)
        ctk.CTkButton(row, text="✕", width=30, fg_color=CARD_2, hover_color="#e5484d",
                      command=lambda: self.remove(it)).pack(side="right", padx=6)
        self.rows.append(it)
        return it

    def remove(self, it):
        it[0].destroy()
        self.rows.remove(it)

    def parts(self):
        out = []
        for _, e1, e2, m in self.rows:
            try:
                a, b = parse(e1.get()), parse(e2.get())
            except ValueError:
                continue
            r = m.get()
            if r in self.names and b > a:
                out.append([a, b, r])
        return out

    def save(self):
        n = len(self.SR.save(self.video, self.parts()))
        self.status.configure(text=f"✓ {n} part(s) saved - used the next time this film is made on this tab.")
        return n

    def fill_scenes(self):
        self.status.configure(text="🔍 Finding the scenes…")

        def work():
            try:
                sc = (self._scan or __import__("auto3d.scenes", fromlist=["scan"]).scan)(self.video)
            except Exception as e:      # noqa
                self.after(0, lambda e=e: self.status.configure(text=f"Scenes not found ({type(e).__name__})."))
                return

            def show():
                for a, b in sc:
                    self.add_row(a, b, "")
                self.status.configure(text=f"{len(sc)} scenes - choose a recipe for the ones that need it.")
            self.after(0, show)
        threading.Thread(target=work, daemon=True).start()
