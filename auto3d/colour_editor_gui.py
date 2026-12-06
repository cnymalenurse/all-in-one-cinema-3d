# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🖌 Full-screen colour inspector & editor - step 10 of ✨ Auto colorize and the 🎨 Colorize tab's colour check.

The window fills the whole screen so every place can be seen clearly and fixed:
  • the list of places the colour check found (left) - ✓ repair used, ✕ original kept, 🖌 edited by you;
  • the picture as big as the screen allows, at full resolution: zoom (mouse wheel, + / -, 100 %, fit), move it
    around (drag with ✋), step frame by frame (← →), jump to the next / previous place (↑ ↓ or Page Up / Down);
  • compare: Repaired · Colorized · Side by side · ⟷ Slider (drag the line) · highlight what the check FOUND or
    what the repair CHANGED;
  • ✨ highlight any area (brush, ▭ rectangle or ✏ free-hand outline) and the program decides what is wrong there and
    repairs it; brushes for the repaired colour, the original colour, a colour you pick (💧 eyedropper) or no
    colour; for this frame / the whole place / the whole shot, following the motion; undo / redo (Ctrl+Z / Ctrl+Y);
  • ✓ Use the repair / ✕ Keep the original colours for each place; 🤖 Auto - the program decides every place;
  • ✓ Save the video with my choices (written in the background - progress shown) or ✕ Keep the colorized video.
Only the colour is ever changed - the brightness and every detail of the picture stay exactly as they were. Your
choices are saved as you go: if the program is closed, they are still there next time."""
import os
import threading

import customtkinter as ctk
import numpy as np

from .tutorial import ACCENT, BG, CARD, CARD_2, MUTED, TEXT

VIEWS = ["Repaired", "Colorized", "Side by side", "⟷ Slider"]
SHOW = ["Nothing highlighted", "What the check found", "What the repair changed"]
WHERE = {"This frame": "frame", "This place": "place", "Whole shot": "shot"}
TOOLS = [("look", "✋ Look"), ("smart", "✨ Repair area"), ("rect", "▭ Area"), ("lasso", "✏ Outline"),
         ("repair", "🩹 Repaired colour"), ("orig", "↩ Original colour"), ("paint", "🎨 Paint"),
         ("grey", "⚪ No colour"), ("drop", "💧 Pick colour")]
GOOD, WARN = "#22c55e", "#f59e0b"


def fmt_t(t):
    t = max(0, t)
    return f"{int(t) // 3600}:{int(t) % 3600 // 60:02d}:{int(t) % 60:02d}.{int((t % 1) * 100):02d}"


class ColourEditor(ctk.CTkToplevel):
    """Review and edit one video. on_done(save: bool) is called once - like the earlier review window, so it
    drops in its place. With save=True the repaired file already contains every choice and edit."""

    def __init__(self, master, item, on_done, index=1, total=1, reader=None, session=None, auto=None, log=print):
        super().__init__(master)
        from . import colour_edit as CE
        from .colour_qc import KINDS
        self.CE, self.KINDS = CE, KINDS
        self.item, self.on_done, self.log = item, on_done, log
        self._done, self._busy, self._imgs = False, False, []
        self.S = session or CE.Session(item["out"], item["repaired"], item["report"], reader=reader,
                                       painter=item.get("painter"))
        self.i = self.S.frame_of(self.S.events[0][0]) if self.S.events else 0
        self.zoom, self.cx, self.cy = 0.0, 0.5, 0.5          # zoom 0 = fit; centre of the view in the picture
        self.view, self.show_mask = VIEWS[0], SHOW[0]
        self.tool, self.where, self.follow, self.size, self.soft = "look", "place", True, 40, 6
        self.ab, self.wipe = (20.0, 25.0), 0.5
        self.stroke, self.pts, self._drag = None, [], None
        name = os.path.basename(item["out"])
        self.title(f"🖌 Colour inspector & editor ({index} of {total}) – {name}")
        self.configure(fg_color=BG)
        self._full_screen()
        self._build(name)
        self.protocol("WM_DELETE_WINDOW", lambda: self._finish(False))
        if auto:                                            # 🤖 auto repair: the program decides everything
            self.after(300, self.auto_all_and_save)
        else:
            self.after(150, self.redraw)

    # ================================================================ layout
    def _full_screen(self):
        try:
            self.state("zoomed")                            # Windows: maximized
        except Exception:       # noqa
            try:
                self.attributes("-zoomed", True)
            except Exception:   # noqa
                pass
        try:
            w, h = int(self.winfo_screenwidth()), int(self.winfo_screenheight())
            self.geometry(f"{w}x{h}+0+0")
        except Exception:       # noqa
            self.geometry("1600x900")
        try:
            self.transient(self.master)
            self.attributes("-topmost", True)
            self.after(800, lambda: self.attributes("-topmost", False))
        except Exception:       # noqa
            pass
        self.bind("<F11>", lambda e: self.attributes("-fullscreen", not self.attributes("-fullscreen")))
        self.bind("<Escape>", lambda e: self._escape())

    def _build(self, name):
        import tkinter as tk
        top = ctk.CTkFrame(self, fg_color=CARD, corner_radius=0)
        top.pack(fill="x")
        rep = self.S.report
        counts = ", ".join(f"{self.KINDS[k]} {v}" for k, v in (rep.get("counts") or {}).items() if v)
        ctk.CTkLabel(top, text=f"🖌  {name}", text_color=TEXT, font=ctk.CTkFont(size=17, weight="bold")).pack(
            side="left", padx=14, pady=8)
        ctk.CTkLabel(top, text=f"{rep.get('bad', 0)} of {rep.get('frames', 0)} frames repaired ({counts})",
                     text_color=MUTED).pack(side="left", padx=8)
        self.view_btn = ctk.CTkSegmentedButton(top, values=VIEWS, command=self._set_view, selected_color=ACCENT)
        self.view_btn.set(self.view)
        self.view_btn.pack(side="right", padx=10)
        self.mask_btn = ctk.CTkOptionMenu(top, values=SHOW, command=self._set_mask, width=210, fg_color=CARD_2)
        self.mask_btn.set(self.show_mask)
        self.mask_btn.pack(side="right", padx=4)
        for txt, cmd in (("Fit", lambda: self._zoom_to(0)), ("100 %", lambda: self._zoom_to(1.0)),
                         ("＋", lambda: self._zoom_by(1.25)), ("－", lambda: self._zoom_by(0.8))):
            ctk.CTkButton(top, text=txt, width=48, fg_color=CARD_2, command=cmd).pack(side="right", padx=2)

        mid = ctk.CTkFrame(self, fg_color="transparent")
        mid.pack(fill="both", expand=True)
        # ---- left: the places
        left = ctk.CTkFrame(mid, fg_color=CARD, corner_radius=0, width=270)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        ctk.CTkLabel(left, text="Places to look at", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=12, pady=(10, 2))
        ctk.CTkLabel(left, text="✓ repair used · ✕ original kept · 🖌 edited", text_color=MUTED,
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12)
        self.places = ctk.CTkScrollableFrame(left, fg_color=CARD_2)
        self.places.pack(fill="both", expand=True, padx=8, pady=6)
        self._place_btns = []
        self._fill_places()
        # ---- right: the tools
        right = ctk.CTkScrollableFrame(mid, fg_color=CARD, corner_radius=0, width=300)
        right.pack(side="right", fill="y")
        self._tools(right)
        # ---- centre: the picture
        centre = ctk.CTkFrame(mid, fg_color=BG)
        centre.pack(side="left", fill="both", expand=True)
        self.where_lbl = ctk.CTkLabel(centre, text="", text_color=TEXT, font=ctk.CTkFont(size=15, weight="bold"))
        self.where_lbl.pack(anchor="w", padx=12, pady=(6, 0))
        self.canvas = tk.Canvas(centre, bg="#0b0b10", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self._down)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._up)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_by(1.15, e))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_by(0.87, e))
        self.canvas.bind("<Motion>", self._hover)
        # ---- bottom: time line + decisions
        bot = ctk.CTkFrame(self, fg_color=CARD, corner_radius=0)
        bot.pack(fill="x")
        nav = ctk.CTkFrame(bot, fg_color="transparent")
        nav.pack(fill="x", padx=10, pady=(8, 2))
        for txt, cmd in (("⏮ Place", lambda: self.goto_place(-1)), ("◀ Frame", lambda: self.step(-1)),
                         ("Frame ▶", lambda: self.step(1)), ("Place ⏭", lambda: self.goto_place(1))):
            ctk.CTkButton(nav, text=txt, width=90, fg_color=CARD_2, command=cmd).pack(side="left", padx=2)
        self.time_lbl = ctk.CTkLabel(nav, text="", text_color=MUTED, width=230)
        self.time_lbl.pack(side="left", padx=8)
        self.slider = ctk.CTkSlider(nav, from_=0, to=max(1, self.S.n - 1), number_of_steps=max(1, self.S.n - 1),
                                    command=lambda v: self.goto(int(v)), progress_color=ACCENT)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        act = ctk.CTkFrame(bot, fg_color="transparent")
        act.pack(fill="x", padx=10, pady=(2, 10))
        self.use_btn = ctk.CTkButton(act, text="✓ Use the repair here", width=190, fg_color=CARD_2,
                                     command=lambda: self.decide("repair"))
        self.use_btn.pack(side="left", padx=2)
        self.keep_btn = ctk.CTkButton(act, text="✕ Keep the original colours here", width=240, fg_color=CARD_2,
                                      command=lambda: self.decide("keep"))
        self.keep_btn.pack(side="left", padx=2)
        ctk.CTkButton(act, text="🤖 Auto - the program decides every place", width=300, fg_color=CARD_2,
                      command=self.auto_all).pack(side="left", padx=8)
        self.save_btn = ctk.CTkButton(act, text="✓  Save the video with my choices", width=280, height=40,
                                      fg_color=ACCENT, font=ctk.CTkFont(size=15, weight="bold"),
                                      command=lambda: self._finish(True))
        self.save_btn.pack(side="right", padx=2)
        ctk.CTkButton(act, text="✕  Keep the colorized video", width=220, height=40, fg_color=CARD_2,
                      command=lambda: self._finish(False)).pack(side="right", padx=6)
        ctk.CTkButton(act, text="▶ Play both", width=110, height=40, fg_color=CARD_2, command=self._play).pack(
            side="right", padx=6)
        self.progress = ctk.CTkProgressBar(bot, progress_color=ACCENT)
        self.status = ctk.CTkLabel(bot, text="", text_color=MUTED)
        self.status.pack(anchor="w", padx=12, pady=(0, 6))
        for key, fn in (("<Left>", lambda e: self.step(-1)), ("<Right>", lambda e: self.step(1)),
                        ("<Up>", lambda e: self.goto_place(-1)), ("<Down>", lambda e: self.goto_place(1)),
                        ("<Prior>", lambda e: self.goto_place(-1)), ("<Next>", lambda e: self.goto_place(1)),
                        ("<Control-z>", lambda e: self.undo()), ("<Control-y>", lambda e: self.redo()),
                        ("<plus>", lambda e: self._zoom_by(1.25)), ("<minus>", lambda e: self._zoom_by(0.8)),
                        ("<Key-0>", lambda e: self._zoom_to(0)), ("<Key-1>", lambda e: self._zoom_to(1.0)),
                        ("<space>", lambda e: self._toggle_compare())):
            self.bind(key, fn)

    def _tools(self, p):
        ctk.CTkLabel(p, text="Fix it yourself", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=10, pady=(10, 2))
        ctk.CTkLabel(p, text="✨ Highlight an area that looks wrong - the program works out what is wrong there and "
                             "repairs it. Or use a brush.", text_color=MUTED, wraplength=270, justify="left",
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=10)
        self._tool_btns = {}
        grid = ctk.CTkFrame(p, fg_color="transparent")
        grid.pack(fill="x", padx=6, pady=6)
        for n, (k, txt) in enumerate(TOOLS):
            b = ctk.CTkButton(grid, text=txt, width=134, height=32, fg_color=ACCENT if k == self.tool else CARD_2,
                              command=lambda k=k: self.set_tool(k))
            b.grid(row=n // 2, column=n % 2, padx=2, pady=2, sticky="ew")
            self._tool_btns[k] = b
        ctk.CTkLabel(p, text="Brush size", text_color=MUTED).pack(anchor="w", padx=10)
        s = ctk.CTkSlider(p, from_=4, to=300, command=lambda v: setattr(self, "size", int(v)))
        s.set(self.size)
        s.pack(fill="x", padx=10)
        ctk.CTkLabel(p, text="Soft edge", text_color=MUTED).pack(anchor="w", padx=10)
        s2 = ctk.CTkSlider(p, from_=0, to=30, command=lambda v: setattr(self, "soft", int(v)))
        s2.set(self.soft)
        s2.pack(fill="x", padx=10)
        ctk.CTkLabel(p, text="The fix covers", text_color=MUTED).pack(anchor="w", padx=10, pady=(8, 0))
        w = ctk.CTkSegmentedButton(p, values=list(WHERE), selected_color=ACCENT,
                                   command=lambda v: setattr(self, "where", WHERE[v]))
        w.set("This place")
        w.pack(fill="x", padx=10)
        fv = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(p, text="Follow the motion of the picture", variable=fv,
                        command=lambda: setattr(self, "follow", bool(fv.get()))).pack(anchor="w", padx=10, pady=6)
        row = ctk.CTkFrame(p, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=(4, 0))
        ctk.CTkLabel(row, text="Paint colour", text_color=MUTED).pack(side="left")
        self.swatch = ctk.CTkButton(row, text="", width=60, height=26, fg_color=self._hex(), hover=False,
                                    command=self._choose_colour)
        self.swatch.pack(side="left", padx=8)
        ctk.CTkButton(row, text="Choose…", width=80, fg_color=CARD_2, command=self._choose_colour).pack(side="left")
        r2 = ctk.CTkFrame(p, fg_color="transparent")
        r2.pack(fill="x", padx=10, pady=8)
        ctk.CTkButton(r2, text="↶ Undo", width=88, fg_color=CARD_2, command=self.undo).pack(side="left", padx=2)
        ctk.CTkButton(r2, text="↷ Redo", width=88, fg_color=CARD_2, command=self.redo).pack(side="left", padx=2)
        ctk.CTkButton(r2, text="🗑 Clear here", width=96, fg_color=CARD_2, command=self.clear_here).pack(side="left",
                                                                                                    padx=2)
        self.info = ctk.CTkLabel(p, text="", text_color=TEXT, wraplength=270, justify="left")
        self.info.pack(anchor="w", padx=10, pady=8)
        ctk.CTkLabel(p, text="Keys: ← → frame · ↑ ↓ place · wheel zoom · Space compare · Ctrl+Z undo · F11 full "
                             "screen", text_color=MUTED, wraplength=270, justify="left",
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10, pady=(8, 12))

    def _fill_places(self):
        for b in self._place_btns:
            try:
                b.destroy()
            except Exception:       # noqa
                pass
        self._place_btns = []
        for e, (a, b, kind, n) in enumerate(self.S.events[:400]):
            st = self.S.status(e)
            btn = ctk.CTkButton(self.places, text=f"{st}  {fmt_t(a)[:-3]}  {self.KINDS.get(kind, kind)}" +
                                (f" ({n})" if n > 1 else ""), anchor="w", height=26, fg_color="transparent",
                                hover_color=CARD, text_color=WARN if "✕" in st else TEXT,
                                command=lambda e=e: self.goto(self.S.event_frames(e)[0]))
            btn.pack(fill="x")
            self._place_btns.append(btn)

    # ================================================================ moving around
    def goto(self, i):
        self.i = max(0, min(self.S.n - 1, int(i)))
        self.redraw()

    def step(self, d):
        self.goto(self.i + d)

    def goto_place(self, d):
        starts = sorted({self.S.event_frames(e)[0] for e in range(len(self.S.events))})
        if not starts:
            return
        if d > 0:
            nxt = next((s for s in starts if s > self.i), starts[0])
        else:
            nxt = next((s for s in reversed(starts) if s < self.i), starts[-1])
        self.goto(nxt)

    def _zoom_to(self, z):
        self.zoom = z
        if z == 0:
            self.cx = self.cy = 0.5
        self.redraw()

    def _zoom_by(self, f, e=None):
        fit = self._fit_scale()
        cur = self.zoom or fit
        self.zoom = max(fit * 0.5, min(16.0, cur * f))
        if e is not None:
            x, y = self._to_img(e.x, e.y)
            if x is not None:
                self.cx, self.cy = x / self._W, y / self._H
        self.redraw()

    def _wheel(self, e):
        self._zoom_by(1.15 if getattr(e, "delta", 0) > 0 else 0.87, e)

    def _toggle_compare(self):
        self.view = "Colorized" if self.view == "Repaired" else "Repaired"
        self.view_btn.set(self.view)
        self.redraw()

    def _set_view(self, v):
        self.view = v
        self.redraw()

    def _set_mask(self, v):
        self.show_mask = v
        self.redraw()

    def set_tool(self, k):
        if k in ("rect", "lasso"):
            self.shape = k
            k = "smart"
        else:
            self.shape = "brush" if k not in ("look", "drop") else None
        self.tool = k
        for key, b in self._tool_btns.items():
            on = key == k and getattr(self, "shape", None) not in ("rect", "lasso") or \
                key == getattr(self, "shape", None)
            b.configure(fg_color=ACCENT if on else CARD_2)
        try:
            self.canvas.configure(cursor="fleur" if k == "look" else ("tcross" if k == "drop" else "crosshair"))
        except Exception:       # noqa
            pass

    def _escape(self):
        if self.stroke is not None:
            self.stroke, self.pts = None, []
            self.redraw()
        else:
            self.set_tool("look")

    # ================================================================ the picture
    def _frames(self):
        """(shown picture, the other one for compare) at full size."""
        fin = self.S.final(self.i)
        orig = self.S.raw("orig", self.i)
        return fin, orig

    def _fit_scale(self):
        cw, ch = max(10, self._cw()), max(10, self._ch())
        W, H = getattr(self, "_W", 1920), getattr(self, "_H", 1080)
        if self.view == "Side by side":
            cw = cw // 2
        return min(cw / W, ch / H)

    def _cw(self):
        try:
            return int(self.canvas.winfo_width())
        except Exception:       # noqa
            return 1280

    def _ch(self):
        try:
            return int(self.canvas.winfo_height())
        except Exception:       # noqa
            return 720

    def compose(self):
        """-> the image shown on the canvas (numpy RGB) and where the picture sits (x0, y0, scale)."""
        import cv2
        fin, orig = self._frames()
        if fin is None:
            return None, (0, 0, 1.0)
        self._H, self._W = fin.shape[:2]
        if self.view == "Colorized":
            pic = orig
        elif self.view == "⟷ Slider":
            pic = fin.copy()
            x = int(self.wipe * self._W)
            pic[:, :x] = orig[:, :x]
            pic[:, max(0, x - 1):x + 1] = (255, 255, 255)
        else:
            pic = fin
        mk = None
        if self.show_mask != SHOW[0]:
            mk = self.S.problem_mask(self.i, "found" if self.show_mask == SHOW[1] else "changed")
        if mk is not None and mk.any():
            pic = pic.copy()
            col = np.array((255, 60, 60) if self.show_mask == SHOW[1] else (60, 200, 255), np.float32)
            pic[mk] = (pic[mk] * 0.55 + col * 0.45).astype(np.uint8)
            edge = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            pic[edge] = col.astype(np.uint8)
        if self.stroke is not None:                     # the area you are highlighting right now
            m = self.stroke > 0
            pic = pic.copy()
            pic[m] = (pic[m] * 0.5 + np.array((255, 220, 0)) * 0.5).astype(np.uint8)
        sc = self.zoom or self._fit_scale()
        cw, ch = self._cw(), self._ch()
        if self.view == "Side by side":
            half = cw // 2
            a = self._crop(orig, sc, half, ch)
            b = self._crop(pic, sc, half, ch)
            out = np.zeros((ch, cw, 3), np.uint8)
            out[:, :half] = a
            out[:, half:half + b.shape[1]] = b[:, :cw - half]
            cv2.putText(out, "Colorized", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(out, "Repaired + your edits", (half + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            return out, self._place(sc, half, ch, offset=half)
        return self._crop(pic, sc, cw, ch), self._place(sc, cw, ch)

    def _place(self, sc, cw, ch, offset=0):
        x0 = cw / 2 - self.cx * self._W * sc + offset
        y0 = ch / 2 - self.cy * self._H * sc
        return x0, y0, sc

    def _crop(self, img, sc, cw, ch):
        """The visible part of the picture at this zoom, as a cw x ch image."""
        import cv2
        x0, y0, _ = self._place(sc, cw, ch)
        out = np.full((ch, cw, 3), 11, np.uint8)
        # visible picture rectangle
        ix0, iy0 = max(0, int(-x0 / sc)), max(0, int(-y0 / sc))
        ix1, iy1 = min(self._W, int((cw - x0) / sc) + 1), min(self._H, int((ch - y0) / sc) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            return out
        part = img[iy0:iy1, ix0:ix1]
        tw, th = max(1, int(round((ix1 - ix0) * sc))), max(1, int(round((iy1 - iy0) * sc)))
        part = cv2.resize(part, (tw, th), interpolation=cv2.INTER_NEAREST if sc >= 2 else cv2.INTER_AREA)
        dx, dy = int(round(x0 + ix0 * sc)), int(round(y0 + iy0 * sc))
        sx, sy = max(0, -dx), max(0, -dy)
        dx, dy = max(0, dx), max(0, dy)
        w, h = min(cw - dx, tw - sx), min(ch - dy, th - sy)
        if w > 0 and h > 0:
            out[dy:dy + h, dx:dx + w] = part[sy:sy + h, sx:sx + w]
        return out

    def redraw(self):
        try:
            img, self._geo = self.compose()
        except Exception as e:      # noqa
            self.status.configure(text=f"Could not show this frame ({type(e).__name__}).")
            return None
        self._update_labels()
        if img is None:
            return None
        try:
            from PIL import Image, ImageTk
            ph = ImageTk.PhotoImage(Image.fromarray(img))
            self._imgs = [ph]
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor="nw", image=ph)
        except Exception:       # noqa  (no screen - tests)
            pass
        self.last_image = img
        return img

    def _update_labels(self):
        evs = self.S.events_at(self.i)
        kinds = ", ".join(self.KINDS.get(self.S.events[e][2], "") for e in evs) or "no problem found here"
        self.where_lbl.configure(text=f"{fmt_t(self.S.t_of(self.i))}  ·  {kinds}")
        self.time_lbl.configure(text=f"frame {self.i + 1} of {self.S.n}  ·  zoom "
                                     f"{int(round((self.zoom or self._fit_scale()) * 100))} %")
        try:
            self.slider.set(self.i)
        except Exception:       # noqa
            pass
        keep = any(self.S.decisions.get(e) == "keep" for e in evs)
        self.use_btn.configure(fg_color=GOOD if evs and not keep else CARD_2,
                               state="normal" if evs else "disabled")
        self.keep_btn.configure(fg_color=WARN if keep else CARD_2, state="normal" if evs else "disabled")
        ops = [op for op in self.S.ops if op["f0"] <= self.i <= op["f1"]]
        self.info.configure(text="\n".join(f"• {self.CE.TOOLS[op['tool']]}" +
                                           (f": {op['why']}" if op.get("why") else "") for op in ops[-6:])
                            or "No edits on this frame.")

    # ================================================================ mouse
    def _to_img(self, x, y):
        x0, y0, sc = getattr(self, "_geo", (0, 0, 1.0))
        if self.view == "Side by side" and x < self._cw() // 2:
            x += self._cw() // 2
        ix, iy = (x - x0) / sc, (y - y0) / sc
        if 0 <= ix < getattr(self, "_W", 0) and 0 <= iy < getattr(self, "_H", 0):
            return ix, iy
        return None, None

    def _down(self, e):
        if self._busy:
            return
        if self.view == "⟷ Slider" and self.tool == "look":
            self._drag = ("wipe", e.x)
            return
        if self.tool == "look":
            self._drag = ("pan", e.x, e.y, self.cx, self.cy)
            return
        x, y = self._to_img(e.x, e.y)
        if x is None:
            return
        if self.tool == "drop":
            return self.pick_colour(x, y)
        self.stroke = np.zeros((self._H, self._W), np.float32)
        self.pts = [(x, y)]
        self._paint_at(x, y)
        self.redraw()

    def _move(self, e):
        if self._drag:
            if self._drag[0] == "wipe":
                x, _ = self._to_img(e.x, e.y)
                if x is not None:
                    self.wipe = x / self._W
            else:
                _, x0, y0, cx, cy = self._drag
                sc = self.zoom or self._fit_scale()
                self.cx, self.cy = cx - (e.x - x0) / (sc * self._W), cy - (e.y - y0) / (sc * self._H)
            self.redraw()
            return
        if self.stroke is None:
            return
        x, y = self._to_img(e.x, e.y)
        if x is None:
            return
        self.pts.append((x, y))
        self._paint_at(x, y)
        self.redraw()

    def _paint_at(self, x, y):
        import cv2
        shape = getattr(self, "shape", "brush")
        if shape == "rect":
            x0, y0 = self.pts[0]
            self.stroke[:] = 0
            cv2.rectangle(self.stroke, (int(x0), int(y0)), (int(x), int(y)), 1.0, -1)
        elif shape == "lasso":
            self.stroke[:] = 0
            if len(self.pts) > 2:
                cv2.fillPoly(self.stroke, [np.array(self.pts, np.int32)], 1.0)
            cv2.polylines(self.stroke, [np.array(self.pts, np.int32)], False, 1.0, 2)
        else:
            if len(self.pts) > 1:
                cv2.line(self.stroke, tuple(map(int, self.pts[-2])), (int(x), int(y)), 1.0, self.size)
            cv2.circle(self.stroke, (int(x), int(y)), max(1, self.size // 2), 1.0, -1)

    def _up(self, e):
        self._drag = None
        if self.stroke is None:
            return
        m = self.stroke
        self.stroke, self.pts = None, []
        if m.sum() < 4:
            return self.redraw()
        self.apply(m)

    def _hover(self, e):
        if self.tool in ("look", "drop") or self._busy:
            return
        try:
            self.canvas.delete("brush")
            if getattr(self, "shape", "brush") == "brush":
                r = self.size / 2 * (self.zoom or self._fit_scale())
                self.canvas.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, outline="#facc15", tags="brush")
        except Exception:       # noqa
            pass

    # ================================================================ edits
    def apply(self, mask):
        """Turn the highlighted area into an edit (✨: the program decides how to repair it)."""
        tool = self.tool
        op = self.S.add(tool, mask, self.i, where=self.where, follow=self.follow, soft=self.soft,
                        ab=self.ab if tool == "paint" else None)
        if tool == "smart":
            self.status.configure(text=f"✨ The program found: {op.get('why', '')}. Repaired on "
                                       f"{op['f1'] - op['f0'] + 1} frame(s).")
        self._fill_places()
        self.redraw()
        return op

    def pick_colour(self, x, y):
        fin, _ = self._frames()
        r = 3
        xi, yi = int(x), int(y)
        patch = fin[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1].reshape(-1, 3).mean(0)
        self.ab = self.CE.ab_of_rgb(tuple(int(v) for v in patch))
        self.swatch.configure(fg_color=self._hex())
        self.set_tool("paint")
        self.status.configure(text="💧 Colour picked - now paint with 🎨 (only the colour changes, never the detail).")
        return self.ab

    def _hex(self):
        from .colour_qc import rgb_from
        L = np.full((1, 1), 160.0, np.float32)
        px = rgb_from(L, np.full((1, 1), self.ab[0], np.float32), np.full((1, 1), self.ab[1], np.float32))[0, 0]
        return "#%02x%02x%02x" % tuple(int(v) for v in px)

    def _choose_colour(self):
        try:
            from tkinter import colorchooser
            got = colorchooser.askcolor(color=self._hex(), parent=self, title="Paint colour")
        except Exception:       # noqa
            return
        if got and got[0]:
            self.ab = self.CE.ab_of_rgb(tuple(int(v) for v in got[0]))
            self.swatch.configure(fg_color=self._hex())
            self.set_tool("paint")

    def undo(self):
        if self.S.undo():
            self._fill_places()
            self.redraw()

    def redo(self):
        if self.S.redo():
            self._fill_places()
            self.redraw()

    def clear_here(self):
        n = self.S.clear(self.i)
        self.status.configure(text=f"🗑 {n} edit(s) removed from this frame.")
        self._fill_places()
        self.redraw()

    def decide(self, what):
        for e in self.S.events_at(self.i):
            self.S.decide(e, what)
        self._fill_places()
        self.redraw()

    def auto_all(self):
        """🤖 The program decides every place: repairs that really make the colours better are kept."""
        k, d = self.S.auto_decide(log=self.log)
        self.status.configure(text=f"🤖 The program decided: {k} repair(s) kept" +
                                   (f", {d} left out (not better than the original)." if d else "."))
        self._fill_places()
        self.redraw()

    def auto_all_and_save(self):
        self.auto_all()
        self._finish(True)

    # ================================================================ finish
    def _play(self):
        for p in (self.item["out"], self.item.get("repaired")):
            try:
                os.startfile(p)         # noqa  (Windows)
            except Exception:       # noqa
                pass

    def _finish(self, save):
        if self._done or self._busy:
            return
        if save and self.S.changed():
            return self._render_then_finish()
        self._close(save)

    def _render_then_finish(self):
        """Write the video with every choice and edit (in the background - the window shows the progress)."""
        self._busy = True
        try:
            self.save_btn.configure(state="disabled", text="💾 Saving…")
            self.progress.pack(fill="x", padx=12, pady=(0, 4))
            self.progress.set(0)
        except Exception:       # noqa
            pass
        out = os.path.splitext(self.item["repaired"])[0] + " (edited)" + os.path.splitext(self.item["repaired"])[1]

        def prog(stage="", fraction=0.0, **k):
            self.after(0, lambda: (self.progress.set(fraction), self.status.configure(
                text=f"{stage} - {fraction:.0%}")))

        def work():
            try:
                self.S.render(out, log=self.log, progress=prog)
                os.replace(out, self.item["repaired"])      # the repaired copy now holds every choice
                self.after(0, lambda: self._close(True))
            except Exception as e:      # noqa
                msg = f"Could not save ({type(e).__name__}: {str(e)[:120]}) - your choices are kept; try again."
                self.after(0, lambda: (setattr(self, "_busy", False), self.status.configure(text=msg),
                                       self.save_btn.configure(state="normal",
                                                               text="✓  Save the video with my choices")))
        self._thread = threading.Thread(target=work, daemon=True, name="colour-edit-save")
        self._thread.start()

    def _close(self, save):
        if self._done:
            return
        self._done = True
        self._busy = False
        self.S.forget()                                   # (finished - the saved edits are not needed any more)
        try:
            self.destroy()
        finally:
            self.on_done(bool(save))
