# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎬 Scene depth editor: per-scene 3D strength for one movie (3D tab, button on each movie row)."""
import threading

import customtkinter as ctk
from PIL import Image

from .config import APP_NAME
from .scenes import LEVELS, fmt_time, scan
from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT

PAGE = 30
_SCENE_CACHE = {}       # path -> scenes (scan once per session)
NAMES = list(LEVELS)


def _level_name(f):
    return min(NAMES, key=lambda n: abs(LEVELS[n] - f))


class SceneDepthEditor(ctk.CTkToplevel):
    def __init__(self, app, row, on_saved=None):
        super().__init__(app)
        from .uiq import UIQueue
        self.ui = UIQueue(self)       # thread-safe screen updates
        self.app, self.row, self.on_saved = app, row, on_saved
        self.title(f"{APP_NAME} – Scene depth")
        self.geometry("900x760")
        self.configure(fg_color=BG)
        self.transient(app)
        self.scenes, self.page, self.thumbs = [], 0, {}
        cur = {(round(a, 3), round(b, 3)): f for a, b, f in getattr(row, "scene_depth", []) or []}
        self.choice = {}            # scene index -> StringVar
        self._cur = cur
        self.stop = threading.Event()

        top = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        top.pack(fill="x", padx=16, pady=(16, 8))
        ctk.CTkLabel(top, text="🎬  Scene depth – " + row.path.replace("\\", "/").split("/")[-1],
                     text_color=TEXT, font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=18,
                                                                                       pady=(12, 2))
        ctk.CTkLabel(top, text="Choose the 3D strength for any scene. 'Auto' keeps the program's own choice. "
                               "Flat 2D = no depth (e.g. on-screen text, credits), Less = calmer (fast action, "
                               "close-ups), More / Max = stronger (landscapes, big moments).",
                     text_color=MUTED, wraplength=840, justify="left").pack(anchor="w", padx=18)
        bar = ctk.CTkFrame(top, fg_color="transparent")
        bar.pack(fill="x", padx=18, pady=10)
        self.all_var = ctk.StringVar(value="Auto")
        ctk.CTkLabel(bar, text="Set every scene to", text_color=MUTED).pack(side="left")
        ctk.CTkOptionMenu(bar, values=NAMES, variable=self.all_var, width=110, fg_color=CARD_2,
                          button_color=BORDER, command=self._set_all).pack(side="left", padx=6)
        ctk.CTkButton(bar, text="💾 Save", width=100, fg_color=ACCENT, command=self._save).pack(side="right")
        ctk.CTkButton(bar, text="Reset all to Auto", width=140, fg_color=CARD_2, hover_color=BORDER,
                      command=lambda: self._set_all("Auto")).pack(side="right", padx=8)
        self.status = ctk.CTkLabel(self, text="Finding scenes…", text_color=MUTED)
        self.status.pack(anchor="w", padx=22)
        self.prog = ctk.CTkProgressBar(self, progress_color=ACCENT)
        self.prog.set(0)
        self.prog.pack(fill="x", padx=22, pady=(2, 6))
        self.list = ctk.CTkScrollableFrame(self, fg_color=CARD, corner_radius=14)
        self.list.pack(fill="both", expand=True, padx=16, pady=(0, 6))
        nav = ctk.CTkFrame(self, fg_color="transparent")
        nav.pack(fill="x", padx=16, pady=(0, 12))
        self.prev_btn = ctk.CTkButton(nav, text="◀ Previous", width=110, fg_color=CARD_2,
                                      command=lambda: self._go(-1))
        self.prev_btn.pack(side="left")
        self.page_lbl = ctk.CTkLabel(nav, text="", text_color=MUTED)
        self.page_lbl.pack(side="left", padx=10)
        self.next_btn = ctk.CTkButton(nav, text="Next ▶", width=110, fg_color=CARD_2, command=lambda: self._go(1))
        self.next_btn.pack(side="left")
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(150, self.lift)
        threading.Thread(target=self._scan, daemon=True).start()

    # ------------------------------------------------------------ scanning
    def _scan(self):
        path = self.row.path
        try:
            sc = _SCENE_CACHE.get(path) or scan(path, progress=lambda f: self.ui.put(lambda: self.prog.set(f)),
                                                stop=self.stop)
        except Exception as e:      # noqa
            self.ui.put(lambda e=e: self.status.configure(text=f"Could not read the scenes: {e}"))
            return
        if sc is None:
            return
        _SCENE_CACHE[path] = sc
        self.ui.put(lambda: self._loaded(sc))

    def _loaded(self, sc):
        self.scenes = sc
        for i, (a, b) in enumerate(sc):
            f = self._cur.get((round(a, 3), round(b, 3)), 1.0)
            self.choice[i] = ctk.StringVar(value=_level_name(f))
        self.prog.pack_forget()
        self._show()

    # ------------------------------------------------------------ pages
    def _go(self, d):
        pages = max(1, (len(self.scenes) + PAGE - 1) // PAGE)
        self.page = min(max(0, self.page + d), pages - 1)
        self._show()

    def _show(self):
        for w in self.list.winfo_children():
            w.destroy()
        pages = max(1, (len(self.scenes) + PAGE - 1) // PAGE)
        lo = self.page * PAGE
        idx = list(range(lo, min(lo + PAGE, len(self.scenes))))
        n_set = sum(1 for v in self.choice.values() if v.get() != "Auto")
        self.status.configure(text=f"{len(self.scenes)} scenes · {n_set} changed")
        self.page_lbl.configure(text=f"Page {self.page + 1} of {pages}")
        self.labels = {}
        for i in idx:
            a, b = self.scenes[i]
            f = ctk.CTkFrame(self.list, fg_color=CARD_2, corner_radius=10)
            f.pack(fill="x", padx=6, pady=3)
            lbl = ctk.CTkLabel(f, text="", width=160, height=90, fg_color="#000000", corner_radius=6)
            lbl.pack(side="left", padx=8, pady=6)
            self.labels[i] = lbl
            ctk.CTkLabel(f, text=f"Scene {i + 1}\n{fmt_time(a)} – {fmt_time(b)}\n({b - a:.0f} s)",
                         text_color=TEXT, justify="left", width=150).pack(side="left", padx=6)
            ctk.CTkSegmentedButton(f, values=NAMES, variable=self.choice[i], selected_color=ACCENT,
                                   command=lambda v: self._count()).pack(side="right", padx=12)
        threading.Thread(target=self._thumbs, args=(idx,), daemon=True).start()

    def _count(self):
        n_set = sum(1 for v in self.choice.values() if v.get() != "Auto")
        self.status.configure(text=f"{len(self.scenes)} scenes · {n_set} changed")

    def _thumbs(self, idx):
        from . import ffmpeg_io as fio
        need = [i for i in idx if i not in self.thumbs]
        if need:
            info = fio.probe(self.row.path)
            times = [min(self.scenes[i][0] + 0.5, (self.scenes[i][0] + self.scenes[i][1]) / 2) for i in need]
            for i, fr in zip(need, fio.read_frames_at(info, times, workers=6)):
                if fr is not None:
                    im = Image.fromarray(fr)
                    im.thumbnail((160, 90))
                    self.thumbs[i] = im
        self.ui.put(lambda: self._put_thumbs(idx))

    def _put_thumbs(self, idx):
        for i in idx:
            lbl = self.labels.get(i)
            if lbl is not None and i in self.thumbs and lbl.winfo_exists():
                im = self.thumbs[i]
                lbl.configure(image=ctk.CTkImage(im, size=im.size))

    # ------------------------------------------------------------ actions
    def _set_all(self, name):
        for v in self.choice.values():
            v.set(name)
        self._count()

    def overrides(self):
        return [[a, b, LEVELS[self.choice[i].get()]] for i, (a, b) in enumerate(self.scenes)
                if self.choice[i].get() != "Auto"]

    def _save(self):
        self.row.scene_depth = self.overrides()
        if self.on_saved:
            self.on_saved(self.row)
        self.status.configure(text=f"✓ Saved {len(self.row.scene_depth)} scene setting(s) for this movie.",
                              text_color=GOOD)
        self.after(700, self._close)

    def _close(self):
        self.stop.set()
        self.destroy()
