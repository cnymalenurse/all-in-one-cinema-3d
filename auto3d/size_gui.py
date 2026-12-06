# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""💾 File-size slider used on every tab: 1.5-15 GB, a ▼ marker at the AI-recommended size for the video, and a
🤖 Auto switch - on: every video is saved at its own recommended size; moving the slider yourself switches Auto off
(your size is then used for every video)."""
import customtkinter as ctk

from .config import MAX_SIZE_GB, MIN_SIZE_GB
from .tutorial import MUTED, TEXT

PAD = 10            # px the slider keeps free at each end (its knob radius) - the marker lines up with the knob


class SizeSlider:
    def __init__(self, parent, var, auto_var, accent, lo=MIN_SIZE_GB, hi=MAX_SIZE_GB, on_auto=None, single=False):
        self.var, self.auto_var, self.lo, self.hi = var, auto_var, float(lo), float(hi)
        self.single = single                 # one movie (📦 Final step): its own size, not "every video"
        self.on_auto = on_auto
        self.rec = None
        self.frame = f = ctk.CTkFrame(parent, fg_color="transparent")
        top = ctk.CTkFrame(f, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkSwitch(top, text="🤖 Auto size", variable=auto_var, progress_color=accent, width=120,
                      font=ctk.CTkFont(size=12, weight="bold"), command=self._auto_toggled).pack(side="left")
        self.rec_lbl = ctk.CTkLabel(top, text="Recommended: add a video", text_color=MUTED,
                                    font=ctk.CTkFont(size=11), anchor="w", justify="left", wraplength=330)
        self.rec_lbl.pack(side="left", padx=(8, 0), fill="x", expand=True)
        self.mark_row = ctk.CTkFrame(f, fg_color="transparent", height=16)
        self.mark_row.pack(fill="x", pady=(4, 0))
        self.marker = ctk.CTkLabel(self.mark_row, text="▼", text_color=accent, height=14,
                                   font=ctk.CTkFont(size=12, weight="bold"))
        r = ctk.CTkFrame(f, fg_color="transparent")
        r.pack(fill="x")
        self.val = ctk.CTkLabel(r, text=f"{var.get():.1f} GB", width=64, text_color=TEXT,
                                font=ctk.CTkFont(size=13, weight="bold"))
        self.slider = ctk.CTkSlider(r, from_=self.lo, to=self.hi, number_of_steps=int(round((self.hi - self.lo) * 10)),
                                    variable=var, button_color=accent, progress_color=accent,
                                    command=self._moved)
        self.slider.pack(side="left", fill="x", expand=True)
        self.val.pack(side="left", padx=(8, 0))
        try:
            self.slider.bind("<Configure>", self._place_marker)      # keep ▼ above the right spot when resized
        except Exception:
            pass
        ends = ctk.CTkFrame(f, fg_color="transparent")
        ends.pack(fill="x")
        ctk.CTkLabel(ends, text=f"{self.lo:.1f} GB", text_color=MUTED, font=ctk.CTkFont(size=10)).pack(side="left")
        ctk.CTkLabel(ends, text=f"{self.hi:.0f} GB  ", text_color=MUTED, font=ctk.CTkFont(size=10)).pack(
            side="right", padx=(0, 64))
        try:
            var.trace_add("write", lambda *a: self.val.configure(text=f"{var.get():.1f} GB"))
        except Exception:
            pass

    def grid(self, **k):
        self.frame.grid(**k)
        return self

    def pack(self, **k):
        self.frame.pack(**k)
        return self

    # ------------------------------------------------------------------ behaviour
    def _moved(self, v):
        self.val.configure(text=f"{float(v):.1f} GB")
        if self.auto_var.get() and self.rec is not None and abs(float(v) - self.rec) > 0.05:
            self.auto_var.set(False)               # your own size from now on
            self._auto_toggled()

    def _auto_toggled(self):
        if self.auto_var.get() and self.rec is not None:
            self.var.set(self.rec)
        self._show_text()
        if self.on_auto:
            try:
                self.on_auto(bool(self.auto_var.get()))
            except Exception:
                pass

    def _place_marker(self, *_):
        if self.rec is None:
            return
        try:
            w = max(1, int(self.slider.winfo_width()))
            self.marker.place(x=int(self.relx(self.rec) * w), rely=0.5, anchor="center")
        except Exception:
            pass

    def relx(self, gb):
        """Where on the slider (0..1 of its width, knob travel only) a size sits."""
        t = (min(max(float(gb), self.lo), self.hi) - self.lo) / max(self.hi - self.lo, 1e-6)
        try:
            w = max(1, self.slider.winfo_width())
            return (PAD + t * max(1, w - 2 * PAD)) / w
        except Exception:
            return t

    def set_recommended(self, gb, why="", name=""):
        """Show the ▼ marker at the recommended size; with 🤖 Auto on, the slider goes there."""
        if gb is None:
            self.rec = None
            self.marker.place_forget()
            self.rec_lbl.configure(text="Recommended: add a video")
            return
        self.rec = round(min(max(float(gb), self.lo), self.hi), 1)
        self._why, self._name = why, name
        self._place_marker()
        if self.auto_var.get():
            self.var.set(self.rec)
        self._show_text()

    def _show_text(self):
        if self.rec is None:
            return
        who = f" for {self._name}" if getattr(self, "_name", "") else ""
        if getattr(self, "single", False):
            mode = ("🤖 Auto: the recommended size for good quality" if self.auto_var.get() else
                    "your own size (switch 🤖 Auto on for the recommended size)")
        else:
            mode = ("🤖 Auto: each video gets its own recommended size" if self.auto_var.get() else
                    "your size is used for every video (switch 🤖 Auto on for the recommended sizes)")
        self.rec_lbl.configure(text=f"▼ Recommended{who}: {self.rec:.1f} GB" +
                               (f" - {self._why}" if getattr(self, "_why", "") else "") + f"\n{mode}")
