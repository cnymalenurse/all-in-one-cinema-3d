# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Popup shown when videos are added on the Upscale tab: choose output size and frame rate per video."""
import os

import customtkinter as ctk

from .framerate import FPS_CHOICES, METHODS, parse_fps
from .restore import fit_size

BG = "#0d0f14"
CARD = "#161922"
CARD2 = "#1d212d"
BORDER = "#262b3a"
TEXT = "#e8eaf0"
MUTED = "#8b91a5"
ACCENT = "#06b6d4"
HOVER = "#0891b2"

SIZES = ["Keep original size", "HD 720p", "Full HD 1080p", "2K 1440p", "4K 2160p"]
# highest frame rate offered for each size (higher rates at 4K would be extremely slow)
MAX_FPS = {"Keep original size": 120, "HD 720p": 120, "Full HD 1080p": 120, "2K 1440p": 120, "4K 2160p": 60}


def size_label(choice, w, h):
    oh, ow = fit_size(w, h, choice)
    return f"{choice}  →  {ow} × {oh}" + ("  (current)" if (ow, oh) == (w - w % 2, h - h % 2) else "")


def fps_options(size_choice, src_fps):
    limit = MAX_FPS.get(size_choice, 120)
    opts = [f"Keep original ({float(src_fps):.3f} fps)" if src_fps else "Keep original"]
    for name, val in FPS_CHOICES.items():
        if not val:
            continue
        f = parse_fps(val)
        if f is not None and float(f) <= limit + 0.01:
            opts.append(name + ("  (current)" if src_fps and f == src_fps else ""))
    return opts


class UpscaleDialog(ctk.CTkToplevel):
    def __init__(self, master, paths, defaults, on_apply):
        """paths: list of video paths. defaults: dict(upscale, fps_choice, fps_method).
        on_apply(paths, settings_dict) is called for the videos the choice applies to."""
        super().__init__(master)
        from .ffmpeg_io import probe
        self.paths, self.on_apply = list(paths), on_apply
        self.info = probe(self.paths[0])
        i = self.info
        self.title("Upscale settings")
        self.geometry("620x470")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(master)
        self.grab_set()

        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=16, pady=16)
        ctk.CTkLabel(card, text="⬆  How should this video be upscaled?", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=20, pady=(16, 4))
        name = os.path.basename(self.paths[0])
        more = f"   (+{len(self.paths) - 1} more)" if len(self.paths) > 1 else ""
        ctk.CTkLabel(card, text=f"🎞  {name}{more}", text_color=MUTED).pack(anchor="w", padx=20)
        ctk.CTkLabel(card, text=f"Now: {i.width} × {i.height} · {float(i.fps):.3f} fps · "
                                f"aspect {i.width / i.height:.2f}:1 (always kept)",
                     text_color=MUTED, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=20, pady=(2, 12))

        g = ctk.CTkFrame(card, fg_color="transparent")
        g.pack(fill="x", padx=20)
        g.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(g, text="Upscale to", text_color=TEXT).grid(row=0, column=0, sticky="w", pady=8, padx=(0, 12))
        self.size_labels = {size_label(c, i.width, i.height): c for c in SIZES}
        start = next((l for l, c in self.size_labels.items() if c == defaults.get("upscale")), list(self.size_labels)[2])
        self.size_var = ctk.StringVar(value=start)
        ctk.CTkOptionMenu(g, values=list(self.size_labels), variable=self.size_var, width=380, fg_color=CARD2,
                          button_color=BORDER, button_hover_color=ACCENT, dynamic_resizing=False,
                          command=lambda v: self._refresh_fps()).grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(g, text="Frame rate", text_color=TEXT).grid(row=1, column=0, sticky="w", pady=8, padx=(0, 12))
        self.fps_var = ctk.StringVar()
        self.fps_menu = ctk.CTkOptionMenu(g, values=["…"], variable=self.fps_var, width=380, fg_color=CARD2,
                                          button_color=BORDER, button_hover_color=ACCENT, dynamic_resizing=False,
                                          command=lambda v: self._refresh_method())
        self.fps_menu.grid(row=1, column=1, sticky="w")
        ctk.CTkLabel(g, text="New frames", text_color=TEXT).grid(row=2, column=0, sticky="w", pady=8, padx=(0, 12))
        inv = {v: k for k, v in METHODS.items()}
        self.method_var = ctk.StringVar(value=inv.get(defaults.get("fps_method", "rife"), list(METHODS)[0]))
        self.method_menu = ctk.CTkOptionMenu(g, values=list(METHODS), variable=self.method_var, width=380,
                                             fg_color=CARD2, button_color=BORDER, button_hover_color=ACCENT,
                                             dynamic_resizing=False)
        self.method_menu.grid(row=2, column=1, sticky="w")
        self.note = ctk.CTkLabel(card, text="", text_color="#f59e0b", wraplength=560, justify="left",
                                 font=ctk.CTkFont(size=12))
        self.note.pack(anchor="w", padx=20, pady=(10, 0))
        self._default_fps = defaults.get("fps_choice", "")
        self._refresh_fps()

        b = ctk.CTkFrame(card, fg_color="transparent")
        b.pack(fill="x", side="bottom", padx=20, pady=16)
        ctk.CTkButton(b, text="✓  Apply to this video", height=38, fg_color=ACCENT, hover_color=HOVER,
                      font=ctk.CTkFont(size=13, weight="bold"),
                      command=lambda: self._apply(self.paths[:1], next_dialog=True)).pack(side="left")
        if len(self.paths) > 1:
            ctk.CTkButton(b, text=f"Apply to all {len(self.paths)} videos", height=38, fg_color=CARD2,
                          hover_color=BORDER, command=lambda: self._apply(self.paths)).pack(side="left", padx=8)
        ctk.CTkButton(b, text="Use tab defaults", height=38, fg_color=CARD2, hover_color=BORDER,
                      command=self.destroy).pack(side="right")
        self.after(150, self.lift)

    def _size(self):
        return self.size_labels[self.size_var.get()]

    def _refresh_fps(self):
        opts = fps_options(self._size(), self.info.fps)
        self.fps_menu.configure(values=opts)
        cur = self.fps_var.get()
        if cur not in opts:
            want = next((o for o in opts if self._default_fps and o.startswith(self._default_fps.split(" (")[0])), None)
            self.fps_var.set(want or opts[0])
        self._refresh_method()

    def _refresh_method(self):
        keep = self.fps_var.get().startswith("Keep") or "(current)" in self.fps_var.get()
        self.method_menu.configure(state="disabled" if keep else "normal")
        size = self._size()
        notes = []
        if "2160" in size:
            notes.append("4K: keep 🤖 Auto size on the tab (or choose 8-15 GB) for best detail; 4K AI upscaling is slow.")
        f = self._fps_value()
        if f and parse_fps(f) and float(parse_fps(f)) > float(self.info.fps) * 1.5:
            notes.append("Raising the frame rate a lot: “Smooth motion” gives the most natural result but takes longest.")
        self.note.configure(text="\n".join(notes))

    def _fps_value(self):
        v = self.fps_var.get()
        if v.startswith("Keep") or "(current)" in v:
            return ""
        return FPS_CHOICES.get(v.replace("  (current)", ""), "")

    def _apply(self, paths, next_dialog=False):
        fps_val = self._fps_value()
        choice = dict(upscale=self._size(), target_fps=fps_val, fps_method=METHODS.get(self.method_var.get(),
                                                                                       "interpolate"),
                      label=self._summary(fps_val))
        rest = self.paths[1:] if next_dialog and len(paths) == 1 else []
        self.on_apply(paths, choice)
        self.destroy()
        if rest:   # ask again for the next video
            self.after(10, lambda: UpscaleDialog(self.master, rest, dict(upscale=choice["upscale"],
                                                                         fps_choice=self.fps_var.get(),
                                                                         fps_method=choice["fps_method"]),
                                                 self.on_apply))

    def _summary(self, fps_val):
        oh, ow = fit_size(self.info.width, self.info.height, self._size())
        fps = parse_fps(fps_val) if fps_val else self.info.fps
        return f"→ {ow} × {oh} · {float(fps):.3f} fps"
