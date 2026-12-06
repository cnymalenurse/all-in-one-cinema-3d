# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔧 Review of the repaired shots - 3D (repair3d.py), any tab (repair_video.py) or colours (colour_qc):
before / after of each one, keep or reject each repair."""
import customtkinter as ctk

from .tutorial import ACCENT, BG, CARD, CARD_2, MUTED, TEXT


def fmt_t(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


class Review3D(ctk.CTkToplevel):
    """on_done(list of bools - use each repair) is called once; closing the window = the suggestions."""

    def __init__(self, master, items, on_done, name="", kind="3d"):
        super().__init__(master)
        from .repair3d import _NAMES
        from .repair_video import NAMES as VNAMES
        _NAMES = dict(_NAMES, **VNAMES)
        what = {"3d": "3D shots", "video": "shots", "colour": "colours"}.get(kind, "shots")
        self.items, self.on_done, self._done, self._imgs = items, on_done, False, []
        self.vars = [ctk.BooleanVar(value=bool(it["better"])) for it in items]
        self.title(f"🔧 Repaired {what}" + (f" – {name}" if name else ""))
        self.geometry("1120x760")
        self.configure(fg_color=BG)
        try:
            self.transient(master)
            self.attributes("-topmost", True)
            self.after(800, lambda: self.attributes("-topmost", False))
        except Exception:
            pass
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text=f"🔧 Repaired {what} - before / after", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=16, pady=(14, 2))
        ctk.CTkLabel(c, wraplength=1050, justify="left", text_color=MUTED, text=(
            ("These shots had a 3D problem and were repaired. Comfort is the 3D check's score (100 = perfectly "
             "comfortable). " if kind == "3d" else "These places had a problem and were repaired. ") +
            "Switched on = the repair goes into the movie; off = that place stays as it was made. Repairs that did "
            "not fix it are already off.")).pack(anchor="w", padx=16)
        box = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12)
        box.pack(fill="both", expand=True, padx=16, pady=10)
        for i, it in enumerate(items):
            r = ctk.CTkFrame(box, fg_color=CARD, corner_radius=10)
            r.pack(fill="x", padx=6, pady=5)
            info = ctk.CTkFrame(r, fg_color="transparent", width=230)
            info.pack(side="left", fill="y", padx=10, pady=8)
            ctk.CTkLabel(info, text=f"{fmt_t(it['a'])} – {fmt_t(it['b'])}", text_color=TEXT,
                         font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w")
            ctk.CTkLabel(info, text=", ".join(_NAMES.get(w, w) for w in it["why"]), text_color=MUTED,
                         wraplength=220, justify="left").pack(anchor="w")
            ctk.CTkLabel(info, text=(f"comfort {it['before']:.0f} → {it['after']:.0f}" if kind == "3d" else
                                     "✓ fixed" if it["better"] else "not fixed"),
                         text_color="#22c55e" if it["better"] else MUTED).pack(anchor="w", pady=(4, 6))
            ctk.CTkSwitch(info, text="Use the repair", variable=self.vars[i], progress_color=ACCENT).pack(anchor="w")
            for key, label in (("thumb_before", "before"), ("thumb_after", "after")):
                col = ctk.CTkFrame(r, fg_color="transparent")
                col.pack(side="left", padx=6, pady=8)
                ctk.CTkLabel(col, text=label, text_color=MUTED).pack(anchor="w")
                pic = ctk.CTkLabel(col, text="", width=380, height=110, fg_color=CARD_2, corner_radius=6)
                pic.pack()
                self._picture(pic, it.get(key))
        b = ctk.CTkFrame(c, fg_color="transparent")
        b.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(b, text="✓ Save the movie with these repairs", width=300, height=42, fg_color=ACCENT,
                      font=ctk.CTkFont(size=15, weight="bold"), command=lambda: self.finish(True)).pack(side="right")
        ctk.CTkButton(b, text="Keep the movie as converted", width=220, height=42, fg_color=CARD_2,
                      command=lambda: self.finish(False)).pack(side="right", padx=8)
        self.protocol("WM_DELETE_WINDOW", lambda: self.finish(None))

    def _picture(self, label, arr):
        if arr is None:
            label.configure(text="(no picture)")
            return
        try:
            from PIL import Image
            im = Image.fromarray(arr)
            im.thumbnail((380, 220))
            ci = ctk.CTkImage(light_image=im, dark_image=im, size=im.size)
            self._imgs.append(ci)
            label.configure(image=ci, width=im.width, height=im.height)
        except Exception:       # noqa
            pass

    def choices(self, use):
        if use is None:
            return [bool(it["better"]) for it in self.items]   # closed: the suggestions
        if not use:
            return [False] * len(self.items)
        return [bool(v.get()) for v in self.vars]

    def finish(self, use):
        if self._done:
            return
        self._done = True
        keep = self.choices(use)
        try:
            self.destroy()
        finally:
            self.on_done(keep)
