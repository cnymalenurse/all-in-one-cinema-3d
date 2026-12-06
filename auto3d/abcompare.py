# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🆚 A/B compare - two settings on the same moment of a film, side by side with a wipe slider.

A and B: the tab's current settings or any 📋 recipe of the tab. Two seconds around the chosen moment are made
with each (the tab's own engine - exactly what the whole film would get) and one frame of each is shown: move the
wipe to see A on the left and B on the right of the line."""
import os
import threading
import tkinter as tk

import customtkinter as ctk
import numpy as np

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, MUTED, TEXT

CLIP_S = 2.0
VIEW_W, VIEW_H = 900, 440
CURRENT = "⚙ Current settings"


def render(make_engine, source, t, settings_a, settings_b, tmp, log=print, stop=None):
    """(frame A, frame B) - the moment t made with both settings."""
    from . import ffmpeg_io as fio
    from .quicktest import _cut
    info = fio.probe(source)
    a0 = max(0.0, min(float(t) - CLIP_S / 2, max(0.0, info.duration - CLIP_S)))
    cut = _cut(source, a0, CLIP_S, os.path.join(tmp, "ab_src.mkv"), info)
    out = []
    for tag, s in (("A", settings_a), ("B", settings_b)):
        if stop is not None and stop.is_set():
            raise InterruptedError
        if hasattr(s, "time_offset"):
            s.time_offset = a0
        dst = os.path.join(tmp, f"ab_{tag}.mkv")
        eng = make_engine(s)
        try:
            eng._repair_clip = True
        except Exception:       # noqa
            pass
        ret = eng.convert(cut, dst)
        ret = ret if isinstance(ret, str) and os.path.exists(ret) else dst
        out.append(fio.read_frame_at(fio.probe(ret), CLIP_S / 2))
    return out[0], out[1]


def wipe(a, b, x):
    """One picture: A left of x (0..1), B right of it, a thin line between."""
    import cv2
    h, w = a.shape[:2]
    if b.shape[:2] != (h, w):
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)
    k = int(round(min(max(x, 0.0), 1.0) * w))
    out = b.copy()
    out[:, :k] = a[:, :k]
    out[:, max(0, k - 1):min(w, k + 1)] = 255
    return out


class ABCompare(ctk.CTkToplevel):
    def __init__(self, app, tab, video, make_engine, current, duration=None):
        super().__init__(app)
        from . import recipes as R
        self.R, self.tab, self.video, self.make_engine, self.current = R, tab, video, make_engine, current
        self.recipes = {r["name"]: r for r in R.listing(tab)}
        self.a = self.b = None
        if duration is None:
            from . import ffmpeg_io as fio
            duration = fio.probe(video).duration
        self.duration = float(duration or 60)
        self.title(f"🆚 A/B compare - {os.path.basename(video)}")
        self.geometry("960x700")
        self.configure(fg_color=BG)
        try:
            self.transient(app)
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        top = ctk.CTkFrame(c, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(14, 6))
        vals = [CURRENT] + list(self.recipes)
        ctk.CTkLabel(top, text="A", text_color=TEXT, font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")
        self.ma = ctk.CTkOptionMenu(top, values=vals, width=240, fg_color=CARD_2, button_color=BORDER)
        self.ma.set(CURRENT)
        self.ma.pack(side="left", padx=6)
        ctk.CTkLabel(top, text="B", text_color=TEXT, font=ctk.CTkFont(size=15, weight="bold")).pack(side="left",
                                                                                                     padx=(14, 0))
        self.mb = ctk.CTkOptionMenu(top, values=vals, width=240, fg_color=CARD_2, button_color=BORDER)
        self.mb.set(vals[1] if len(vals) > 1 else CURRENT)
        self.mb.pack(side="left", padx=6)
        self.go = ctk.CTkButton(top, text="▶ Compare", width=120, fg_color=ACCENT, command=self.compare)
        self.go.pack(side="right")
        tr = ctk.CTkFrame(c, fg_color="transparent")
        tr.pack(fill="x", padx=16)
        ctk.CTkLabel(tr, text="Moment", text_color=MUTED).pack(side="left")
        self.t = ctk.CTkSlider(tr, from_=0, to=max(self.duration, 1.0), command=self._t_moved)
        self.t.set(self.duration / 3)
        self.t.pack(side="left", fill="x", expand=True, padx=8)
        self.t_lbl = ctk.CTkLabel(tr, text="", text_color=TEXT, width=80)
        self.t_lbl.pack(side="left")
        self._t_moved(self.duration / 3)
        self.canvas = tk.Canvas(c, width=VIEW_W, height=VIEW_H, bg="#111", highlightthickness=0)
        self.canvas.pack(pady=8)
        self.wipe_s = ctk.CTkSlider(c, from_=0, to=1, command=lambda v: self.show())
        self.wipe_s.set(0.5)
        self.wipe_s.pack(fill="x", padx=16)
        ctk.CTkLabel(c, text="◀ A          wipe          B ▶", text_color=MUTED).pack()
        self.status = ctk.CTkLabel(c, text="Choose A and B and a moment, then ▶ Compare.", text_color=MUTED)
        self.status.pack(anchor="w", padx=16, pady=(4, 12))

    def _t_moved(self, v):
        from .scene_recipes_gui import fmt
        self.t_lbl.configure(text=fmt(v))

    def settings_for(self, choice):
        return self.current() if choice == CURRENT else self.R.settings_of(self.recipes[choice])

    def compare(self, wait=False):
        from .config import FOLDERS
        sa, sb = self.settings_for(self.ma.get()), self.settings_for(self.mb.get())
        t = float(self.t.get())
        tmp = os.path.join(FOLDERS["temp"], "ab_compare")
        os.makedirs(tmp, exist_ok=True)
        self.go.configure(state="disabled")
        self.status.configure(text="⏳ Making the moment with A and with B…")

        def work():
            try:
                a, b = render(self.make_engine, self.video, t, sa, sb, tmp)
                err = None
            except Exception as e:      # noqa
                a = b = None
                err = e

            def done():
                self.go.configure(state="normal")
                if err is not None:
                    self.status.configure(text=f"Compare failed: {type(err).__name__}: {str(err)[:120]}")
                    return
                self.a, self.b = a, b
                self.status.configure(text=f"A = {self.ma.get()}  ·  B = {self.mb.get()}")
                self.show()
            self.after(0, done)
        th = threading.Thread(target=work, daemon=True)
        th.start()
        if wait:
            th.join()
        return th

    def show(self):
        if self.a is None or self.b is None:
            return None
        pic = wipe(self.a, self.b, float(self.wipe_s.get()))
        try:
            from PIL import Image, ImageTk
            im = Image.fromarray(np.ascontiguousarray(pic))
            im.thumbnail((VIEW_W, VIEW_H))
            self._img = ImageTk.PhotoImage(im)
            self.canvas.delete("all")
            self.canvas.create_image(VIEW_W // 2, VIEW_H // 2, image=self._img)
        except Exception:       # noqa
            pass
        return pic
