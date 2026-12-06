# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🖌 Fix the colours of an area - window (see area_fix.py).

Find the frame, drag a box around the area whose colours look wrong, choose ✨ Auto (the program repairs it) or
🎚 Manual (your sliders / 🎨 exact colour), check the before / after, set the time it is used for, ➕ Add the fix.
✓ Apply fixes all of them in one pass (or, from step 10, hands them back to be applied with the other repairs)."""
import os
import threading
import tkinter as tk

import customtkinter as ctk

from .tutorial import ACCENT, BG, CARD, CARD_2, MUTED, TEXT

VIEW_W, VIEW_H = 820, 461
GOOD = "#22c55e"


def fmt_t(t):
    t = max(0, int(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def parse_t(txt, default=0.0):
    """'1:02:03', '62:03', '3723' or '3723.5' -> seconds."""
    try:
        parts = [float(p) for p in str(txt).strip().split(":")]
    except ValueError:
        return default
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


class AreaFixWindow(ctk.CTkToplevel):
    """on_fixes(fixes) set: the fixes are handed back (step 10) instead of applied here."""

    def __init__(self, master, video, log=print, t_range=None, on_fixes=None, reader=None, duration=None, fps=None,
                 model="", ask_colour=None):
        super().__init__(master)
        from . import area_fix as AF
        self.AF, self.video, self.log, self.reader, self.on_fixes = AF, video, log, reader, on_fixes
        self.model, self.ask_colour = model, ask_colour or self._ask_colour
        if duration is None or fps is None:
            from . import ffmpeg_io as fio
            self._info = fio.probe(video)
            duration, fps = self._info.duration, self._info.fps
        self.duration, self.fps = float(duration or 1.0), float(fps or 24.0)
        a, b = t_range or (0.0, self.duration)
        self.range = (float(a), float(min(b, self.duration)))
        self.t = (self.range[0] + self.range[1]) / 2
        self.frame, self._img, self._view, self.rect, self._drag = None, None, None, None, None
        self.fixes, self._busy, self.show_before, self.working = [], 0, False, False
        self.title(f"🖌 Fix the colours of an area – {os.path.basename(video)}")
        self.geometry("1240x760")
        self.configure(fg_color=BG)
        try:
            self.transient(master)
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, wraplength=1180, justify="left", text_color=MUTED, text=(
            "1. Find the frame.  2. DRAG a box around the area whose colours look wrong (a face, a dress, a wall…).  "
            "3. ✨ Auto - the program repairs it - or 🎚 Manual - you set it.  4. Check before / after, set the time "
            "it is used for and ➕ Add the fix. Only the colour changes; detail and shading stay. 🏃 Follow keeps "
            "the box on the thing as it moves.")).pack(anchor="w", padx=16, pady=(12, 6))
        body = ctk.CTkFrame(c, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16)
        left = ctk.CTkFrame(body, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, width=VIEW_W, height=VIEW_H, bg="#111", highlightthickness=0, cursor="tcross")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        nav = ctk.CTkFrame(left, fg_color="transparent")
        nav.pack(fill="x", pady=6)
        for txt, d in (("◀ 10 s", -10), ("◀ 1 s", -1)):
            ctk.CTkButton(nav, text=txt, width=64, fg_color=CARD_2, command=lambda d=d: self.go(self.t + d)).pack(
                side="left", padx=2)
        self.t_lbl = ctk.CTkLabel(nav, text="", text_color=TEXT, width=80)
        self.t_lbl.pack(side="left", padx=6)
        for txt, d in (("1 s ▶", 1), ("10 s ▶", 10)):
            ctk.CTkButton(nav, text=txt, width=64, fg_color=CARD_2, command=lambda d=d: self.go(self.t + d)).pack(
                side="left", padx=2)
        self.before_b = ctk.CTkButton(nav, text="👁 Showing: after", width=150, fg_color=CARD_2,
                                      command=self.toggle_before)
        self.before_b.pack(side="right")
        self.slider = ctk.CTkSlider(left, from_=0, to=max(self.duration, 1.0), command=self._slide)
        self.slider.pack(fill="x", pady=(0, 4))
        self.slider.set(self.t)
        right = ctk.CTkScrollableFrame(body, fg_color=CARD_2, corner_radius=12, width=330)
        right.pack(side="left", fill="y", padx=(12, 0))
        self.mode = ctk.StringVar(value="✨ Auto")
        ctk.CTkSegmentedButton(right, values=["✨ Auto", "🎚 Manual"], variable=self.mode,
                               command=lambda v: self._mode_changed()).pack(fill="x", padx=8, pady=(10, 4))
        self.mode_note = ctk.CTkLabel(right, text="", text_color=MUTED, wraplength=300, justify="left",
                                      font=ctk.CTkFont(size=11))
        self.mode_note.pack(anchor="w", padx=10)
        self.man = ctk.CTkFrame(right, fg_color="transparent")
        self.sliders = {}
        for key, label, lo, hi, val in (("hue", "Colour (turn)", -180, 180, 0), ("warmth", "Warmth", -1, 1, 0),
                                        ("tint", "Tint (green ↔ magenta)", -1, 1, 0),
                                        ("sat", "Colour strength", 0, 2, 1), ("bright", "Brightness", -25, 25, 0)):
            ctk.CTkLabel(self.man, text=label, text_color=TEXT).pack(anchor="w", padx=4)
            s = ctk.CTkSlider(self.man, from_=lo, to=hi, command=lambda v: self._changed())
            s.set(val)
            s.pack(fill="x", padx=4, pady=(0, 4))
            self.sliders[key] = s
        prow = ctk.CTkFrame(self.man, fg_color="transparent")
        prow.pack(fill="x", padx=4, pady=4)
        ctk.CTkButton(prow, text="🎨 Exact colour…", width=130, fg_color=CARD, command=self.pick_colour).pack(
            side="left")
        self.colour_sw = tk.Label(prow, text="  none  ", bg="#333", fg="white")
        self.colour_sw.pack(side="left", padx=6)
        ctk.CTkButton(prow, text="✕", width=30, fg_color=CARD, command=lambda: self.set_colour(None)).pack(
            side="left")
        self.only_like = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(self.man, text="🎯 Only this colour (not what is behind it)", variable=self.only_like,
                        command=self._changed).pack(anchor="w", padx=4, pady=(2, 4))
        ctk.CTkButton(self.man, text="↺ Reset sliders", width=120, fg_color=CARD, command=self.reset_sliders).pack(
            anchor="w", padx=4, pady=(2, 6))
        self.target = None
        tr = ctk.CTkFrame(right, fg_color="transparent")
        tr.pack(fill="x", padx=8, pady=(8, 0))
        ctk.CTkLabel(tr, text="Use it from", text_color=TEXT).grid(row=0, column=0, sticky="w")
        self.from_e = ctk.CTkEntry(tr, width=90)
        self.from_e.grid(row=0, column=1, padx=4)
        ctk.CTkLabel(tr, text="to", text_color=TEXT).grid(row=0, column=2)
        self.to_e = ctk.CTkEntry(tr, width=90)
        self.to_e.grid(row=0, column=3, padx=4)
        self.from_e.insert(0, fmt_t(self.range[0]))
        self.to_e.insert(0, fmt_t(self.range[1]))
        qr = ctk.CTkFrame(right, fg_color="transparent")
        qr.pack(fill="x", padx=8, pady=4)
        ctk.CTkButton(qr, text="⇤ from here", width=96, fg_color=CARD, command=lambda: self._set_entry(
            self.from_e, self.t)).pack(side="left")
        ctk.CTkButton(qr, text="to here ⇥", width=96, fg_color=CARD, command=lambda: self._set_entry(
            self.to_e, self.t)).pack(side="left", padx=4)
        ctk.CTkButton(qr, text="whole video", width=96, fg_color=CARD, command=self._whole).pack(side="left")
        self.follow = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(right, text="🏃 Follow the area as it moves", variable=self.follow).pack(anchor="w", padx=8,
                                                                                                pady=4)
        ctk.CTkButton(right, text="➕ Add this fix", height=36, fg_color=ACCENT, command=self.add_fix).pack(
            fill="x", padx=8, pady=(6, 4))
        ctk.CTkLabel(right, text="Fixes", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=10, pady=(8, 0))
        self.list = ctk.CTkFrame(right, fg_color="transparent")
        self.list.pack(fill="x", padx=6)
        bot = ctk.CTkFrame(c, fg_color="transparent")
        bot.pack(fill="x", padx=16, pady=(6, 12))
        self.status = ctk.CTkLabel(bot, text="", text_color=MUTED)
        self.status.pack(side="left")
        self.apply_b = ctk.CTkButton(bot, text="", width=260, height=40, fg_color=ACCENT,
                                     font=ctk.CTkFont(size=14, weight="bold"), command=self.apply)
        self.apply_b.pack(side="right")
        ctk.CTkButton(bot, text="Close", width=100, height=40, fg_color=CARD_2, command=self.close).pack(
            side="right", padx=8)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._mode_changed()
        self._refresh_list()
        self.go(self.t)

    # ------------------------------------------------------------------ settings
    def params(self):
        p = {k: float(s.get()) for k, s in self.sliders.items()}
        p["colour"] = self.target
        p["only_like"] = bool(self.only_like.get())
        return p

    def current(self):
        """The fix being set up now (or None without a box)."""
        if self.rect is None:
            return None
        t0 = parse_t(self.from_e.get(), self.range[0])
        t1 = parse_t(self.to_e.get(), self.range[1])
        mode = "manual" if self.mode.get().startswith("🎚") else "auto"
        return self.AF.new_fix(self.rect, min(t0, t1), max(t0, t1), mode, self.params() if mode == "manual" else None,
                               bool(self.follow.get()))

    def _mode_changed(self):
        manual = self.mode.get().startswith("🎚")
        if manual:
            self.man.pack(fill="x", padx=6, after=self.mode_note)
        else:
            self.man.pack_forget()
        self.mode_note.configure(text=(
            "You set it: the sliders, or 🎨 the exact colour the area should be." if manual else
            "The program finds what is wrong in the box and repairs it on every frame: too red / green, patchy, "
            "unreal skin, colour too strong for its light, or no colour (it takes the colour around it)."))
        self._changed()

    def _changed(self):
        if self.frame is not None:
            self._paint()

    def reset_sliders(self):
        for k, s in self.sliders.items():
            s.set(1 if k == "sat" else 0)
        self.set_colour(None)

    def _ask_colour(self, title):
        from tkinter import colorchooser
        rgb, _ = colorchooser.askcolor(title=title, parent=self)
        return tuple(int(c) for c in rgb) if rgb else None

    def pick_colour(self):
        rgb = self.ask_colour("The colour this area should be")
        if rgb:
            self.set_colour(rgb)

    def set_colour(self, rgb):
        if rgb is None:
            self.target = None
            self.colour_sw.configure(text="  none  ", bg="#333")
        else:
            import numpy as np
            _, a, b = self.AF.to_lab(np.array([[rgb]], np.uint8))
            self.target = (float(a[0, 0]), float(b[0, 0]))
            self.colour_sw.configure(text="        ", bg="#%02x%02x%02x" % tuple(rgb))
        self._changed()

    def _set_entry(self, e, t):
        e.delete(0, "end")
        e.insert(0, fmt_t(t))

    def _whole(self):
        self._set_entry(self.from_e, 0)
        self._set_entry(self.to_e, self.duration)

    # ------------------------------------------------------------------ the frame
    def _read(self, t):
        if self.reader:
            return self.reader(self.video, t)
        from . import ffmpeg_io as fio
        return fio.read_frame_at(self._info, t)

    def _slide(self, v):
        self._pending = float(v)
        self.after(150, lambda v=float(v): self.go(v) if getattr(self, "_pending", None) == v else None)

    def go(self, t):
        t = min(max(0.0, float(t)), max(0.0, self.duration - 1 / self.fps))
        self.t = t
        self.t_lbl.configure(text=fmt_t(t))
        try:
            self.slider.set(t)
        except Exception:
            pass
        self._busy += 1
        n = self._busy

        def work():
            fr = self._read(t)
            self.after(0, lambda: self._show(fr) if n == self._busy else None)
        threading.Thread(target=work, daemon=True, name="area-frame").start()

    def _show(self, fr):
        self.frame = fr
        if fr is None:
            self.status.configure(text="This frame could not be read.")
            return
        self._paint()

    def toggle_before(self):
        self.show_before = not self.show_before
        self.before_b.configure(text="👁 Showing: before" if self.show_before else "👁 Showing: after")
        self._paint()

    def preview_frame(self):
        """The frame as it will look (every fix added + the one being set up), or as it is (before)."""
        if self.frame is None or self.show_before:
            return self.frame
        fixes = [f for f in self.fixes if f["t0"] <= self.t <= f["t1"]]
        cur = self.current()
        if cur is not None:
            fixes.append(cur)
        try:
            return self.AF.preview(self.frame, fixes)
        except Exception as e:      # noqa
            self.status.configure(text=f"Preview failed ({type(e).__name__}).")
            return self.frame

    def _paint(self):
        show = self.preview_frame()
        if show is None:
            return
        try:
            from PIL import Image, ImageTk
            im = Image.fromarray(show)
            im.thumbnail((VIEW_W, VIEW_H))
            self._view = (im.width, im.height, (VIEW_W - im.width) // 2, (VIEW_H - im.height) // 2)
            self._img = ImageTk.PhotoImage(im)
            self.canvas.delete("all")
            self.canvas.create_image(self._view[2], self._view[3], anchor="nw", image=self._img)
            w, h, ox, oy = self._view
            for f in self.fixes:
                if f["t0"] <= self.t <= f["t1"]:
                    x, y, rw, rh = f["rect"]
                    self.canvas.create_rectangle(ox + x * w, oy + y * h, ox + (x + rw) * w, oy + (y + rh) * h,
                                                 outline=GOOD, width=2, dash=(4, 3))
            if self.rect is not None:
                x, y, rw, rh = self.rect
                self.canvas.create_rectangle(ox + x * w, oy + y * h, ox + (x + rw) * w, oy + (y + rh) * h,
                                             outline="white", width=2)
        except Exception:       # noqa
            pass
        if self.rect is None:
            self.status.configure(text="Drag a box around the area to fix.")
        else:
            found = ""
            if self.mode.get().startswith("✨") and self.frame is not None:
                try:
                    found = self.AF.diagnose(self.frame, self.rect)
                except Exception:       # noqa
                    found = ""
            self.status.configure(text=(f"✨ Found: {found}. " if found else "") +
                                  "Check the picture (👁 before / after), then ➕ Add this fix.")

    # ------------------------------------------------------------------ drawing the box
    def _xy(self, e):
        if self._view is None:
            return None
        w, h, ox, oy = self._view
        return min(max((e.x - ox) / w, 0.0), 1.0), min(max((e.y - oy) / h, 0.0), 1.0)

    def _press(self, e):
        self._drag = self._xy(e)

    def _move(self, e):
        p = self._xy(e)
        if self._drag is None or p is None or self._view is None:
            return
        w, h, ox, oy = self._view
        x0, y0 = self._drag
        self.canvas.delete("drag")
        self.canvas.create_rectangle(ox + x0 * w, oy + y0 * h, ox + p[0] * w, oy + p[1] * h, outline="white",
                                     width=2, dash=(3, 2), tags="drag")

    def _release(self, e):
        p = self._xy(e)
        if self._drag is None or p is None:
            return
        self.set_rect(self._drag, p)
        self._drag = None

    def set_rect(self, p0, p1):
        x0, x1 = sorted((p0[0], p1[0]))
        y0, y1 = sorted((p0[1], p1[1]))
        if x1 - x0 < 0.01 or y1 - y0 < 0.01:
            return
        self.rect = (x0, y0, x1 - x0, y1 - y0)
        self._paint()

    # ------------------------------------------------------------------ fixes
    def add_fix(self):
        f = self.current()
        if f is None:
            self.status.configure(text="Drag a box around the area first.")
            return None
        self.fixes.append(f)
        self.rect = None
        self.reset_sliders()
        self._refresh_list()
        self._paint()
        return f

    def remove(self, i):
        if 0 <= i < len(self.fixes):
            self.fixes.pop(i)
        self._refresh_list()
        self._paint()

    def _refresh_list(self):
        for w in self.list.winfo_children():
            w.destroy()
        for i, f in enumerate(self.fixes):
            row = ctk.CTkFrame(self.list, fg_color=CARD, corner_radius=8)
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=("✨ Auto" if f["mode"] == "auto" else "🎚 Manual") +
                         f"  {fmt_t(f['t0'])}–{fmt_t(f['t1'])}" + ("  🏃" if f["follow"] else ""),
                         text_color=TEXT).pack(side="left", padx=6)
            ctk.CTkButton(row, text="▶", width=28, fg_color=CARD_2,
                          command=lambda f=f: self.go((f["t0"] + f["t1"]) / 2)).pack(side="right", padx=2)
            ctk.CTkButton(row, text="✕", width=28, fg_color=CARD_2, command=lambda i=i: self.remove(i)).pack(
                side="right")
        n = len(self.fixes)
        if self.on_fixes is not None:
            self.apply_b.configure(text=f"✓ Done - {n} fix(es) with the other repairs" if n else "✓ Done")
        else:
            self.apply_b.configure(text=f"✓ Apply {n} fix(es) to the video" if n else "✓ Apply (add a fix first)")

    def apply(self):
        if self.working:
            return
        if self.on_fixes is not None:                     # step 10: applied with the other repairs
            cb, self.on_fixes = self.on_fixes, None
            fixes = list(self.fixes)
            self.destroy()
            cb(fixes)
            return
        if not self.fixes:
            self.status.configure(text="Add a fix first (drag a box, then ➕ Add this fix).")
            return
        self.working = True
        self.apply_b.configure(state="disabled", text="🖌 Fixing…")
        fixes = list(self.fixes)

        def prog(stage="", fraction=0.0, **k):
            self.after(0, lambda: self.status.configure(text=f"{stage} - {fraction:.0%}"))

        def work():
            try:
                n = self.AF.apply(self.video, fixes, log=self.log, progress=prog, model=self.model)
                msg = f"✓ Done - {n} frame(s) changed. The video as it was is kept (↶ Previous versions)."
            except Exception as e:      # noqa
                msg = f"The fixes could not be applied ({type(e).__name__}: {str(e)[:120]}) - the video is unchanged."
            self.after(0, lambda: self._applied(msg))
        threading.Thread(target=work, daemon=True, name="area-fix").start()

    def _applied(self, msg):
        self.working = False
        self.fixes = []
        self.status.configure(text=msg)
        self.log("🖌 " + msg)
        self._refresh_list()
        self.apply_b.configure(state="normal")
        self.go(self.t)

    def close(self):
        if self.working:
            self.status.configure(text="Please wait - the fixes are being applied.")
            return
        cb = self.on_fixes
        self.on_fixes = None
        self.destroy()
        if cb is not None:
            cb([])
