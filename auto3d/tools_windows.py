# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""☰ Tools windows: ↶ Previous versions, 📁 Watch folder, ⌨ Keyboard shortcuts."""
import os
import time

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT

SHORTCUTS = [("Ctrl + O", "add videos to this tab"), ("F5", "▶ Start this tab"), ("Esc", "■ Stop this tab"),
             ("Ctrl + 1 … 6", "go to a tab (3D, Restore, Colorize, Upscale, All-in-One, Audio)"),
             ("Ctrl + R", "📋 recipes of this tab"), ("Ctrl + Shift + F", "📦 final step"),
             ("Ctrl + Shift + S", "🏁 start here"), ("F1", "❓ help")]


def _win(master, title, size="720x560"):
    w = ctk.CTkToplevel(master)
    w.title(title)
    w.geometry(size)
    w.configure(fg_color=BG)
    try:
        w.transient(master)
    except Exception:
        pass
    c = ctk.CTkFrame(w, fg_color=CARD, corner_radius=14)
    c.pack(fill="both", expand=True, padx=14, pady=14)
    ctk.CTkLabel(c, text=title, text_color=TEXT, font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=16,
                                                                                                pady=(14, 4))
    return w, c


class PreviousVersions:
    def __init__(self, app):
        from . import versions as V
        self.app, self.V = app, V
        self.w, c = _win(app, "↶ Previous versions")
        ctk.CTkLabel(c, wraplength=660, justify="left", text_color=MUTED, text=(
            f"Before a finished movie is changed in place (repairs, per-scene settings, colour repair), the version "
            f"before is kept for {V.DAYS} days - only while its drive has room. ↶ puts it back (the current one is "
            "kept in its place, so that can be undone too).")).pack(anchor="w", padx=16)
        self.on = ctk.BooleanVar(value=V.ENABLED)
        ctk.CTkSwitch(c, text="Keep the version before", variable=self.on, progress_color=ACCENT,
                      command=self._toggle).pack(anchor="w", padx=16, pady=6)
        self.box = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12)
        self.box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.refresh()

    def _toggle(self):
        self.V.ENABLED = bool(self.on.get())
        try:
            self.app.settings_extra["keep_versions"] = self.V.ENABLED
            self.app._save_settings()
        except Exception:       # noqa
            pass

    def refresh(self):
        for w in self.box.winfo_children():
            w.destroy()
        items = self.V.listing()
        if not items:
            ctk.CTkLabel(self.box, text="No previous versions kept.", text_color=MUTED).pack(anchor="w", padx=8,
                                                                                               pady=8)
        for e in items:
            r = ctk.CTkFrame(self.box, fg_color=CARD, corner_radius=8)
            r.pack(fill="x", pady=3)
            ctk.CTkLabel(r, text=f"{os.path.basename(e['original'])}\n{time.strftime('%Y-%m-%d %H:%M', time.localtime(e['time']))}"
                                 f" · {e.get('why', '')} · {e.get('size', 0) / 1024 ** 3:.2f} GB", text_color=TEXT,
                         justify="left").pack(side="left", padx=10, pady=6)
            ctk.CTkButton(r, text="🗑", width=36, fg_color=CARD_2, hover_color="#e5484d",
                          command=lambda e=e: (self.V.delete(e), self.refresh())).pack(side="right", padx=4)
            ctk.CTkButton(r, text="↶ Restore", width=100, fg_color=ACCENT,
                          command=lambda e=e: (self.V.restore(e, log=self.app._log), self.refresh())).pack(
                side="right", padx=4)


class WatchWindow:
    def __init__(self, app):
        from . import recipes as R
        self.app = app
        cfg = dict(app.settings_extra.get("watch") or {})
        self.w, c = _win(app, "📁 Watch folder", "720x420")
        ctk.CTkLabel(c, wraplength=660, justify="left", text_color=MUTED, text=(
            "Every video copied into the folder is made by itself with the 📋 recipe (its tab does the work) - "
            "once it has finished copying and nothing else is running. The job-complete window and 🔔 sound tell "
            "you when it is done.")).pack(anchor="w", padx=16)
        g = ctk.CTkFrame(c, fg_color="transparent")
        g.pack(fill="x", padx=16, pady=8)
        self.folder = ctk.StringVar(value=cfg.get("folder", ""))
        self.out = ctk.StringVar(value=cfg.get("out_dir", ""))
        names = [f"{r['name']} ({r['tab']})" for r in R.listing()]
        self._names = {f"{r['name']} ({r['tab']})": r["name"] for r in R.listing()}
        for i, (lab, var, pick) in enumerate((("Watch this folder", self.folder, True),
                                              ("Save finished videos to (empty = next to them)", self.out, True))):
            ctk.CTkLabel(g, text=lab, text_color=TEXT).grid(row=i, column=0, sticky="w", pady=4)
            ctk.CTkEntry(g, textvariable=var, width=380).grid(row=i, column=1, padx=6)
            ctk.CTkButton(g, text="📂", width=36, fg_color=CARD_2,
                          command=lambda v=var: self._pick(v)).grid(row=i, column=2)
        ctk.CTkLabel(g, text="With the recipe", text_color=TEXT).grid(row=2, column=0, sticky="w", pady=4)
        self.recipe = ctk.CTkOptionMenu(g, values=names or ["(save a 📋 recipe first)"], width=380, fg_color=CARD_2,
                                        button_color=BORDER)
        cur = next((k for k, v in self._names.items() if v == cfg.get("recipe")), None)
        self.recipe.set(cur or (names[0] if names else "(save a 📋 recipe first)"))
        self.recipe.grid(row=2, column=1, padx=6, sticky="w")
        self.on = ctk.BooleanVar(value=bool(cfg.get("on")))
        ctk.CTkSwitch(c, text="📁 Watch the folder", variable=self.on, progress_color=ACCENT).pack(anchor="w",
                                                                                                    padx=16)
        self.status = ctk.CTkLabel(c, text="", text_color=MUTED)
        self.status.pack(anchor="w", padx=16, pady=4)
        ctk.CTkButton(c, text="✓ Save", width=110, fg_color=ACCENT, command=self.save).pack(anchor="e", padx=16,
                                                                                            pady=10)

    def _pick(self, var):
        from tkinter import filedialog
        d = filedialog.askdirectory(parent=self.w)
        if d:
            var.set(d)

    def save(self):
        rec = self._names.get(self.recipe.get())
        cfg = {"on": bool(self.on.get()) and bool(rec) and os.path.isdir(self.folder.get()),
               "folder": self.folder.get().strip(), "out_dir": self.out.get().strip(), "recipe": rec}
        self.app.settings_extra["watch"] = cfg
        try:
            self.app._save_settings()
            self.app.watch_config(cfg)
        except Exception:       # noqa
            pass
        self.status.configure(text="📁 Watching." if cfg["on"] else "Not watching (choose a folder and a recipe).")
        return cfg


def shortcuts_window(app):
    w, c = _win(app, "⌨ Keyboard shortcuts", "560x400")
    for k, what in SHORTCUTS:
        r = ctk.CTkFrame(c, fg_color="transparent")
        r.pack(fill="x", padx=16, pady=2)
        ctk.CTkLabel(r, text=k, text_color=ACCENT, width=150, anchor="w",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        ctk.CTkLabel(r, text=what, text_color=TEXT, anchor="w").pack(side="left")
    return w
