# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔍 Smart analyse report window + glue that applies recommendations to every tab."""
import os

import customtkinter as ctk

from .config import APP_NAME
from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT

TAB_NAMES = {"allinone": "✨ All-in-One", "restore": "🧹 Restore", "color": "🎨 Colorize", "upscale": "⬆ Upscale",
             "audio": "🔊 Audio", "3d": "🎬 3D"}


def vram(app):
    return getattr(getattr(app, "hw_profile", None), "vram_gb", 8) or 8


def apply_all(app, a):
    """Set the recommended settings on every tab's controls."""
    from .smart import for_tab
    done = []
    for key in ("allinone", "restore", "color", "upscale", "audio"):
        try:
            page = app.get_page(key)
            mode = getattr(page, "automatic_settings_var", None)
            if mode is not None and not mode.get():
                continue
            if hasattr(page, "apply_smart"):
                page.apply_smart(*for_tab(key, a, vram(app)), a)
                try:        # from now on, anything you change by hand on that tab is kept
                    page._smart_snap = page.collect().to_dict()
                except Exception:
                    pass
                done.append(key)
        except Exception as e:      # noqa
            app._log(f"Smart settings for {key} skipped: {e}")
    try:
        if not app.automatic_settings_var.get():
            return done
        app.apply_smart_3d(*for_tab("3d", a, vram(app)))
        try:
            app._smart_snap = app._collect().to_dict()
        except Exception:
            pass
        done.append("3d")
    except Exception as e:          # noqa
        app._log(f"Smart settings for 3D skipped: {e}")
    return done


class SmartReport(ctk.CTkToplevel):
    def __init__(self, app, a, tab, others=0, applied=None):
        super().__init__(app)
        from .smart import for_tab
        self.app, self.a = app, a
        self.title(f"{APP_NAME} – Smart analysis")
        self.geometry("820x720")
        self.configure(fg_color=BG)
        self.transient(app)
        body = ctk.CTkScrollableFrame(self, fg_color=BG)
        body.pack(fill="both", expand=True, padx=12, pady=12)

        def card(title, color=ACCENT):
            c = ctk.CTkFrame(body, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
            c.pack(fill="x", pady=6)
            ctk.CTkLabel(c, text=title, text_color=color, font=ctk.CTkFont(size=15, weight="bold")).pack(
                anchor="w", padx=16, pady=(12, 4))
            return c

        c = card("🔍  " + os.path.basename(a["path"]), TEXT)
        ctk.CTkLabel(c, text=a["summary"], text_color=MUTED, wraplength=740, justify="left").pack(
            anchor="w", padx=16, pady=(0, 12))
        _, why = for_tab(tab, a, vram(app))
        c = card(f"✓ Set automatically on {TAB_NAMES.get(tab, tab)}" + (f" (and for {others} more video"
                                                                       f"{'s' if others > 1 else ''})" if others else ""),
                 GOOD)
        for w in why:
            ctk.CTkLabel(c, text="•  " + w, text_color=TEXT, wraplength=740, justify="left").pack(anchor="w", padx=16)
        ctk.CTkFrame(c, height=8, fg_color="transparent").pack()
        c = card("💡 Recommended for you to try (manual improvements)", "#f59e0b")
        for t in a["tips"]:
            ctk.CTkLabel(c, text=t, text_color=TEXT, wraplength=740, justify="left").pack(anchor="w", padx=16,
                                                                                         pady=2)
        ctk.CTkFrame(c, height=8, fg_color="transparent").pack()
        c = card("Every tab's best settings for this video")
        for key in ("allinone", "restore", "color", "upscale", "audio", "3d"):
            _, w = for_tab(key, a, vram(app))
            ctk.CTkLabel(c, text=f"{TAB_NAMES[key]}:  " + " ".join(w), text_color=MUTED, wraplength=740,
                         justify="left", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=16, pady=2)
        bar = ctk.CTkFrame(c, fg_color="transparent")
        bar.pack(fill="x", padx=16, pady=12)
        self.all_btn = ctk.CTkButton(bar, text="Apply best settings to ALL tabs", fg_color=ACCENT,
                                     command=self._apply_all)
        self.all_btn.pack(side="left")
        if applied:
            self.all_btn.configure(text=f"✓ Already applied to all {len(applied)} tabs - apply again",)
        ctk.CTkButton(bar, text="Close", fg_color=CARD_2, hover_color=BORDER, command=self.destroy).pack(side="right")
        self.all_var = ctk.BooleanVar(value=bool(app.settings_extra.get("smart_all", True)))
        ctk.CTkCheckBox(c, text="After an analysis, set the best settings on ALL tabs (not only this one)",
                        variable=self.all_var, command=self._all).pack(anchor="w", padx=16, pady=(0, 6))
        self.auto_var = ctk.BooleanVar(value=bool(app.settings_extra.get("smart_auto", True)))
        ctk.CTkCheckBox(c, text="Analyse automatically whenever I add videos", variable=self.auto_var,
                        command=self._auto).pack(anchor="w", padx=16, pady=(0, 12))
        self.after(150, self.lift)

    def _all(self):
        self.app.settings_extra["smart_all"] = bool(self.all_var.get())
        self.app._save_settings()

    def _auto(self):
        self.app.settings_extra["smart_auto"] = bool(self.auto_var.get())
        self.app._save_settings()

    def _apply_all(self):
        done = apply_all(self.app, self.a)
        self.all_btn.configure(text=f"✓ Applied to {len(done)} tabs", state="disabled")
