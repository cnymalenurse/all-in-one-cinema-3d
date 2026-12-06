# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📋 Recipes window (every tab): save the tab's settings under a name, ▶ start with one, share them."""
import os

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT


class RecipesWindow(ctk.CTkToplevel):
    def __init__(self, app, tab, collect, start=None, title="", video=None):
        """collect() -> the tab's settings now; start(settings) runs the tab with them; video() -> the tab's first
        video (for 🎬 per-scene settings)."""
        super().__init__(app)
        self._video = video
        from . import recipes as R
        self.app, self.tab, self.collect, self.start_fn, self.R = app, tab, collect, start, R
        self.title(f"📋 Recipes - {title or tab}")
        self.geometry("720x560")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text=f"📋 Recipes for {title or tab}", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=16, pady=(14, 2))
        ctk.CTkLabel(c, wraplength=660, justify="left", text_color=MUTED, text=(
            "A recipe is this tab's settings saved under a name (for example \"My Quest 3D - Pop-out, 6 GB\"). "
            "▶ Start runs the videos on this tab with it; recipes also work on the command line, in the 📁 watch "
            "folder, for 🎬 per-scene settings and in the A/B compare. Export one to share it.")).pack(
            anchor="w", padx=16)
        top = ctk.CTkFrame(c, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=10)
        self.name = ctk.CTkEntry(top, placeholder_text="Name for the current settings…", width=320)
        self.name.pack(side="left")
        ctk.CTkButton(top, text="💾 Save current settings", fg_color=ACCENT, command=self.save_current).pack(
            side="left", padx=8)
        ctk.CTkButton(top, text="⬇ Import…", width=90, fg_color=CARD_2, hover_color=BORDER,
                      command=self.import_dialog).pack(side="right")
        if video is not None:
            ctk.CTkButton(c, text="🎬 Per-scene settings for the first video…", fg_color=CARD_2, hover_color=BORDER,
                          command=self.per_scene).pack(anchor="w", padx=16)
        self.list = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12)
        self.list.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        self.status = ctk.CTkLabel(c, text="", text_color=MUTED)
        self.status.pack(anchor="w", padx=16, pady=(0, 12))
        self.refresh()

    def refresh(self):
        for w in self.list.winfo_children():
            w.destroy()
        rs = self.R.listing(self.tab)
        if not rs:
            ctk.CTkLabel(self.list, text="No recipes yet - set the tab up the way you like, give it a name and "
                                         "press 💾.", text_color=MUTED).pack(anchor="w", padx=8, pady=8)
        for r in rs:
            row = ctk.CTkFrame(self.list, fg_color=CARD, corner_radius=8)
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(row, text=f"📋 {r['name']}", text_color=TEXT, font=ctk.CTkFont(size=13, weight="bold")).pack(
                side="left", padx=10, pady=6)
            ctk.CTkLabel(row, text=r.get("saved", ""), text_color=MUTED, font=ctk.CTkFont(size=11)).pack(side="left")
            for txt, fn in (("🗑", lambda n=r["name"]: self.delete(n)), ("⬆ Export…", lambda n=r["name"]: self.export(n)),
                            ("▶ Start with it", lambda r=r: self.start(r))):
                ctk.CTkButton(row, text=txt, width=40 if txt == "🗑" else 110, height=28,
                              fg_color=ACCENT if txt.startswith("▶") else CARD_2, hover_color=BORDER,
                              command=fn).pack(side="right", padx=4)

    def per_scene(self):
        v = self._video() if self._video else None
        if not v:
            self.status.configure(text="Add a video to the tab first.")
            return None
        from .scene_recipes_gui import SceneRecipes
        return SceneRecipes(self.master, self.tab, v)

    def save_current(self, name=None):
        name = (name or self.name.get()).strip()
        if not name:
            self.status.configure(text="Type a name first.")
            return None
        p = self.R.save(name, self.tab, self.collect())
        self.status.configure(text=f"💾 Saved: {name}")
        self.refresh()
        return p

    def start(self, r):
        if self.start_fn is None:
            return
        self.start_fn(self.R.settings_of(r))
        self.status.configure(text=f"▶ Started with {r['name']}")
        try:
            self.destroy()
        except Exception:
            pass

    def delete(self, name):
        self.R.delete(name)
        self.refresh()

    def export(self, name, dest=None):
        if dest is None:
            from tkinter import filedialog
            dest = filedialog.asksaveasfilename(parent=self, defaultextension=self.R.EXT, initialfile=name,
                                                filetypes=[("Recipe", "*" + self.R.EXT)])
        if dest:
            self.status.configure(text=f"⬆ Exported: {self.R.export(name, dest)}")

    def import_dialog(self, path=None):
        if path is None:
            from tkinter import filedialog
            path = filedialog.askopenfilename(parent=self, filetypes=[("Recipe", "*" + self.R.EXT), ("All", "*.*")])
        if path:
            try:
                n = self.R.import_file(path)
                self.status.configure(text=f"⬇ Imported: {n}")
            except Exception as e:      # noqa
                self.status.configure(text=f"Not a recipe: {e}")
            self.refresh()
