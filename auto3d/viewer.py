# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Full-screen comparison window: side by side, split slider (wipe), before, after.
Follows the page's preview (PREVIEW / LIVE / RESULT) automatically."""
import customtkinter as ctk
import numpy as np
from PIL import Image

from . import live

BG = "#05060a"
BAR = "#161922"
MUTED = "#8b91a5"
TEXT = "#e8eaf0"
ACCENT = "#7c5cff"


def _pick(images):
    """(before, after_same_shape, after_full) from a page's preview dict."""
    before = images.get("Before", images.get("Original"))
    after = images.get("After", images.get("Anaglyph"))
    full = images.get("After", images.get("3D frame", images.get("Side-by-side", after)))
    return before, after, full


def _fit(img, w, h):
    s = min(w / img.width, h / img.height)
    return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)


SCREEN_SHARE = 0.625      # 🖥 the live preview window: 62.5 % of the screen's width and height, centred


def screen_share_geometry(win, share=SCREEN_SHARE):
    """'WxH+X+Y' covering `share` of the screen, centred (in CustomTkinter units, which it scales by DPI)."""
    try:
        sw, sh = int(win.winfo_screenwidth()), int(win.winfo_screenheight())
        try:
            scale = float(win._get_window_scaling()) or 1.0
        except Exception:
            scale = 1.0
        w, h = int(sw * share / scale), int(sh * share / scale)
        x, y = int((sw - sw * share) / 2 / scale), int((sh - sh * share) / 2 / scale)
        return f"{max(640, w)}x{max(420, h)}+{x}+{y}"
    except Exception:
        return "1400x860"


class CompareWindow(ctk.CTkToplevel):
    def __init__(self, master, page, title, on_close=None):
        super().__init__(master)
        self.page, self.on_close = page, on_close
        self.title(f"{title} – compare")
        self.geometry(screen_share_geometry(self, SCREEN_SHARE))
        self.minsize(640, 420)
        self.configure(fg_color=BG)
        self.split = 0.5
        self.full = False
        self._last_id = None
        self._img = None
        live.HIRES = True

        bar = ctk.CTkFrame(self, fg_color=BAR, corner_radius=0, height=52)
        bar.pack(fill="x")
        self.badge = ctk.CTkLabel(bar, text="", corner_radius=10, height=26, text_color="white",
                                  font=ctk.CTkFont(size=12, weight="bold"))
        self.badge.pack(side="left", padx=14, pady=12)
        self.caption = ctk.CTkLabel(bar, text="", text_color=MUTED)
        self.caption.pack(side="left")
        self.mode = ctk.StringVar(value="Split slider")
        ctk.CTkSegmentedButton(bar, values=["Side by side", "Split slider", "Before", "After"], variable=self.mode,
                               selected_color=ACCENT, command=lambda v: self.redraw(force=True)).pack(
            side="right", padx=(6, 14))
        ctk.CTkButton(bar, text="⛶  Full screen (F11)", width=150, fg_color="#232838", hover_color="#2d3346",
                      command=self.toggle_full).pack(side="right", padx=6)
        self.top_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(bar, text="📌 On top", width=90, variable=self.top_var, progress_color=ACCENT,
                      command=lambda: self.attributes("-topmost", bool(self.top_var.get()))).pack(side="right", padx=6)
        self.updated = ctk.CTkLabel(bar, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.updated.pack(side="right", padx=6)
        self.canvas = ctk.CTkLabel(self, text="Waiting for a preview…  (press Preview, or start a job)",
                                   text_color=MUTED, fg_color=BG)
        self.canvas.pack(fill="both", expand=True)
        self.hint = ctk.CTkLabel(self, text="Split slider: move the mouse / drag over the picture · "
                                            "Double-click or F11: full screen · Esc: leave full screen · "
                                            "Drag this window to another monitor first to show it full screen there",
                                 text_color=MUTED, fg_color=BG, font=ctk.CTkFont(size=11))
        self.hint.pack(fill="x", pady=(0, 6))
        for w in (self.canvas,):
            w.bind("<B1-Motion>", self._drag)
            w.bind("<Button-1>", self._drag)
            w.bind("<Double-Button-1>", lambda e: self.toggle_full())
        self.bind("<F11>", lambda e: self.toggle_full())
        self.bind("<Escape>", lambda e: self.toggle_full(False))
        self._size = None
        self.bind("<Configure>", self._resized)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(150, self.lift)
        self._tick()

    def toggle_full(self, state=None):
        self.full = (not self.full) if state is None else state
        self.attributes("-fullscreen", self.full)

    def close(self):
        live.HIRES = False
        if self.on_close:
            try:
                self.on_close()
            except Exception:
                pass
        self.destroy()

    def _drag(self, e):
        if self.mode.get() == "Split slider" and self._img is not None:
            self.split = min(1.0, max(0.0, e.x / max(1, self.canvas.winfo_width())))
            self.redraw(force=True)

    def _resized(self, _e=None):
        size = (self.canvas.winfo_width(), self.canvas.winfo_height())
        if size != self._size:
            self._size = size
            self.after_idle(lambda: self.redraw(force=True))

    def _tick(self):
        if not self.winfo_exists():
            return
        try:
            b = self.page.pv_badge.cget("text").strip()
            self.badge.configure(text=f"  {b}  ", fg_color=self.page.pv_badge.cget("fg_color"))
            self.caption.configure(text=self.page.pv_caption.cget("text"))
        except Exception:
            pass
        self.redraw()
        self.after(300, self._tick)

    def redraw(self, force=False):
        images = getattr(self.page, "preview_images", None)
        if not images:
            return
        if not force and id(images) == self._last_id:
            return
        if id(images) != self._last_id:
            import time
            self.updated.configure(text="updated " + time.strftime("%H:%M:%S"))
        self._last_id = id(images)
        before, after, full = _pick(images)
        if before is None or after is None:
            return
        W = max(200, self.canvas.winfo_width())
        H = max(200, self.canvas.winfo_height())
        mode = self.mode.get()
        if mode == "Before":
            img = _fit(Image.fromarray(before), W, H)
        elif mode == "After":
            img = _fit(Image.fromarray(full), W, H)
        elif mode == "Side by side":
            a = full
            if before.shape[0] != a.shape[0]:
                bw = int(round(before.shape[1] * a.shape[0] / before.shape[0]))
                before = np.asarray(Image.fromarray(before).resize((bw, a.shape[0])))
            img = _fit(Image.fromarray(np.concatenate([before, a], axis=1)), W, H)
        else:   # split slider: before on the left of the line, after on the right
            A = _fit(Image.fromarray(after), W, H)
            B = Image.fromarray(before).resize(A.size, Image.LANCZOS)
            x = int(A.width * self.split)
            comp = A.copy()
            comp.paste(B.crop((0, 0, x, A.height)), (0, 0))
            arr = np.asarray(comp).copy()
            arr[:, max(0, x - 1):x + 1] = (255, 255, 255)
            img = Image.fromarray(arr)
        self._img = img
        ci = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.canvas.configure(image=ci, text="")
        self.canvas._ref = ci
