# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🏁 For beginners (and everyone):
  • 🧑 Beginner / 🛠 Advanced (header): Beginner hides each tab's expert cards (fine-tuning sliders, depth filters,
    manual colour settings, frame-rate and FFmpeg filters) - what's left is: add a video → ▶ Start. Advanced shows
    everything. Nothing is lost: the hidden settings keep their values.
  • 🏁 "What do you want to make?" - on the very first start and with 🏁 Start here: big buttons that set up the
    right tab for the job and ask for the video(s).
  • Drop a movie anywhere on the window: the same buttons ask what to do with it."""
import os

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT

GOALS = [   # key, title, what it does
    ("colorize", "🎨 Colorize an old black & white film", "✨ Auto colorize does everything - you only choose the look"),
    ("quest", "🥽 Make it 3D for my VR headset", "Meta Quest / Vision Pro / other headsets - Full SBS, ready to play"),
    ("tv3d", "📺 Make it 3D for my 3D TV / projector", "the 3D layout your TV or projector understands"),
    ("restore", "🧹 Clean up a damaged or old film", "scratches, dust, flicker, shaky picture"),
    ("upscale", "🔍 Make it sharper (upscale)", "to 1080p or 4K with AI"),
    ("allinone", "✨ Make it look its best - all at once", "clean up, colour, sharpen and sound in one go"),
    ("audio", "🔊 Better sound / subtitles", "clear voices, surround sound, AI subtitles"),
    ("shrink", "📦 Shrink it or change MP4 / MKV", "the 📦 final step: your size, the recommended size suggested"),
]


# ------------------------------------------------------------------ 🧑 / 🛠 mode
class Modes:
    """Hides / shows widgets marked advanced, keeping their place."""

    def __init__(self):
        self.widgets, self.mode = [], "advanced"

    def mark(self, *ws):
        for w in ws:
            if w is not None and w not in self.widgets:
                self.widgets.append(w)
                if self.mode == "beginner":
                    self._hide(w)

    def set(self, mode):
        self.mode = mode
        for w in list(self.widgets):
            try:
                (self._hide if mode == "beginner" else self._show)(w)
            except Exception:       # noqa  (a widget that is gone)
                pass

    @staticmethod
    def _hide(w):
        mgr = w.winfo_manager()
        if mgr == "pack":
            info = dict(w.pack_info())
            sibs = list(w.master.pack_slaves())
            i = sibs.index(w) if w in sibs else -1
            nxt = sibs[i + 1] if 0 <= i < len(sibs) - 1 else None
            w._mode_state = ("pack", info, nxt)
            w.pack_forget()
        elif mgr == "grid":
            w._mode_state = ("grid", None, None)
            w.grid_remove()

    @staticmethod
    def _show(w):
        st = getattr(w, "_mode_state", None)
        if not st:
            return
        kind, info, nxt = st
        w._mode_state = None
        if kind == "pack":
            info = {k: v for k, v in info.items() if k != "in"}
            if nxt is not None and nxt.winfo_manager() == "pack":
                w.pack(before=nxt, **info)
            else:
                w.pack(**info)
        else:
            w.grid()


# ------------------------------------------------------------------ 🏁 what do you want to make?
def do_goal(app, goal, paths=None, ask=None):
    """Set up the right tab for the goal and add the videos. -> the tab key used"""
    if goal == "shrink":
        app.open_final_step(paths or None)
        return "final"
    if paths is None:
        ask = ask or (lambda: _ask_files(app))
        paths = ask()
        if not paths:
            return None
    tab = {"quest": "3d", "tv3d": "3d", "colorize": "color"}.get(goal, goal)
    if tab == "3d":
        app.show_page("3d")
        try:
            app._headset_preset("Meta Quest" if goal == "quest" else "3D TV / projector")
        except Exception:       # noqa
            pass
        app._add_paths(list(paths))
    else:
        page = app.get_page(tab)
        app.show_page(tab)
        page.add_paths(list(paths))
        if goal == "colorize":
            try:
                app._log("🎨 Press ✨ Auto colorize - it does the rest (you only choose the look).")
                page.auto_btn.configure(border_width=3, border_color="#f59e0b")
            except Exception:       # noqa
                pass
    return tab


def _ask_files(app):
    from tkinter import filedialog
    try:
        from .gui import VIDEO_EXT
        exts = " ".join("*" + e for e in VIDEO_EXT)
    except Exception:       # noqa
        exts = "*.mp4 *.mkv *.avi *.mov"
    return list(filedialog.askopenfilenames(parent=app, title="Choose the video(s)",
                                            filetypes=[("Videos", exts), ("All files", "*.*")]) or [])


class StartScreen(ctk.CTkToplevel):
    """🏁 Big buttons. paths given (a dropped movie): 'What should happen with it?'"""

    def __init__(self, app, paths=None, first=False):
        super().__init__(app)
        self.app, self.paths = app, list(paths or [])
        self.title("🏁 What do you want to make?")
        self.geometry("760x720")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
            self.attributes("-topmost", True)
            self.after(800, lambda: self.attributes("-topmost", False))
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        c.pack(fill="both", expand=True, padx=16, pady=16)
        head = ("🎬 What should happen with " + (os.path.basename(self.paths[0]) if len(self.paths) == 1 else
                                               f"these {len(self.paths)} videos") + "?") if self.paths else \
            ("👋 Welcome! What do you want to make?" if first else "🏁 What do you want to make?")
        ctk.CTkLabel(c, text=head, text_color=TEXT, font=ctk.CTkFont(size=20, weight="bold"),
                     wraplength=680, justify="left").pack(anchor="w", padx=20, pady=(16, 2))
        ctk.CTkLabel(c, text="Choose one - the program sets up the right tab for you.", text_color=MUTED).pack(
            anchor="w", padx=20)
        if first:                                       # 🆓 + ⚠ on the very first start
            from .config import FREE_NOTICE, HEAVY_NOTICE
            for t, col in ((FREE_NOTICE, "#22c55e"), (HEAVY_NOTICE, "#f59e0b")):
                ctk.CTkLabel(c, text=t, text_color=col, wraplength=680, justify="left",
                             font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=20, pady=(4, 0))
        box = ctk.CTkScrollableFrame(c, fg_color="transparent")
        box.pack(fill="both", expand=True, padx=14, pady=8)
        if self.paths:
            cur = getattr(app, "current_page_key", lambda: None)()
            if cur and cur != "help":
                self._button(box, "add", f"➕ Add to this tab ({cur})", "keep working where you are")
        for g, t, d in GOALS:
            self._button(box, g, t, d)
        if first:
            m = ctk.CTkFrame(c, fg_color="transparent")
            m.pack(fill="x", padx=20, pady=(4, 0))
            ctk.CTkLabel(m, text="I am …", text_color=TEXT).pack(side="left")
            self.mode = ctk.CTkSegmentedButton(m, values=["🧑 new to this (Beginner)", "🛠 experienced (Advanced)"],
                                               selected_color=ACCENT, command=self._mode)
            cur = getattr(app, "settings_extra", {}).get("mode", "beginner")
            self.mode.set("🧑 new to this (Beginner)" if cur == "beginner" else "🛠 experienced (Advanced)")
            self.mode.pack(side="left", padx=8)
        ctk.CTkButton(c, text="Close", width=100, fg_color=CARD_2, hover_color=BORDER, command=self.destroy).pack(
            anchor="e", padx=20, pady=12)

    def _button(self, box, goal, title, desc):
        b = ctk.CTkButton(box, text=f"{title}\n{desc}", anchor="w", height=62, corner_radius=12, fg_color=CARD_2,
                          hover_color=ACCENT, text_color=TEXT, font=ctk.CTkFont(size=15, weight="bold"),
                          command=lambda: self.choose(goal))
        b.pack(fill="x", pady=4)

    def _mode(self, v):
        try:
            self.app.set_mode("beginner" if "Beginner" in v else "advanced")
        except Exception:       # noqa
            pass

    def choose(self, goal):
        if goal == "add":
            page = self.app.current_page()
            (page.add_paths if page is not None else self.app._add_paths)(self.paths)
        else:
            do_goal(self.app, goal, self.paths or None)
        try:
            self.app.settings_extra["welcome_done"] = True
            self.app._save_settings()
        except Exception:       # noqa
            pass
        self.destroy()
