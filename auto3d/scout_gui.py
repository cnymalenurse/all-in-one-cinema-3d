# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔭 Model scout window (☰ Tools) + the monthly scout in the background (model_scout.py)."""
import threading

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT


class ScoutWindow(ctk.CTkToplevel):
    def __init__(self, app):
        super().__init__(app)
        from . import model_scout as MS
        from .uiq import UIQueue
        self.app, self.MS, self.ui, self.worker = app, MS, UIQueue(self), None
        self.stop = threading.Event()
        self.title("🔭 Model scout")
        self.geometry("760x640")
        self.configure(fg_color=BG)
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="🔭  Model scout - new free AI models, only if they are better", text_color=TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", padx=18, pady=(14, 4))
        ctk.CTkLabel(c, wraplength=700, justify="left", text_color=MUTED, text=(
            "Looks on Hugging Face for new free colour and depth models (free licence, used by many people, no "
            "code of their own). Each one is tried in a trial folder on this PC and only ADOPTED when it measured "
            "better: colour models must come closer to the real colours of real photos than your best model; depth "
            "models must be clearly sharper, agree with your depth models and not be much slower. Adopted models "
            "get 🔭 in the menus - ✕ Remove takes one back. Nothing is downloaded while a job runs.")).pack(
            anchor="w", padx=18)
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=8)
        self.go = ctk.CTkButton(row, text="🔍 Scout now", fg_color=ACCENT, command=self.scout)
        self.go.pack(side="left")
        ctk.CTkButton(row, text="■ Stop", width=80, fg_color=CARD_2, hover_color=BORDER,
                      command=self.stop.set).pack(side="left", padx=8)
        st = MS.state()
        self.auto = ctk.BooleanVar(value=bool(st.get("auto", True)))
        ctk.CTkCheckBox(row, text="Scout once a month by itself (when the PC is free)", variable=self.auto,
                        command=self._save).pack(side="left", padx=8)
        self.list = ctk.CTkScrollableFrame(c, fg_color=CARD_2, corner_radius=12)
        self.list.pack(fill="both", expand=True, padx=18, pady=8)
        self.status = ctk.CTkLabel(c, text="", text_color=MUTED, wraplength=700, justify="left")
        self.status.pack(anchor="w", padx=18, pady=(0, 12))
        self.protocol("WM_DELETE_WINDOW", lambda: (self.stop.set(), self.destroy()))
        self.refresh()

    def _save(self):
        st = self.MS.state()
        st["auto"] = bool(self.auto.get())
        self.MS.save_state(st)

    def refresh(self):
        for w in self.list.winfo_children():
            w.destroy()
        st = self.MS.state()
        ad = st.get("adopted", {})
        ctk.CTkLabel(self.list, text=f"Adopted ({len(ad)})", text_color=TEXT,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(8, 2))
        for name, a in ad.items():
            box = ctk.CTkFrame(self.list, fg_color=CARD, corner_radius=8)
            box.pack(fill="x", padx=8, pady=3)
            ctk.CTkLabel(box, text=f"{name}  ({'colour' if a['kind'] == 'colour' else 'depth'}, {a['when']})",
                         text_color=GOOD).pack(anchor="w", padx=10, pady=(6, 0))
            ctk.CTkLabel(box, text=a["entry"].get("note", ""), text_color=MUTED, wraplength=640,
                         justify="left").pack(anchor="w", padx=10)
            ctk.CTkButton(box, text="✕ Remove", width=90, fg_color=CARD_2, hover_color=BORDER,
                          command=lambda n=name: (self.MS.remove(n, log=self._log), self.refresh())).pack(
                anchor="e", padx=10, pady=(0, 6))
        tried = [(r, t) for r, t in st.get("tried", {}).items() if not t.get("ok")]
        ctk.CTkLabel(self.list, text=f"Tried and not adopted ({len(tried)})", text_color=TEXT,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(10, 2))
        for r, t in tried[-40:]:
            ctk.CTkLabel(self.list, text=f"✕ {r} - {t['why']}", text_color=MUTED, wraplength=680,
                         justify="left").pack(anchor="w", padx=12)

    def _log(self, m):
        self.ui.put(lambda: self.status.configure(text=m))
        try:
            self.app._log(m)
        except Exception:       # noqa
            pass

    def scout(self):
        busy = self.app.busy_tool() if hasattr(self.app, "busy_tool") else None
        if busy:
            self.status.configure(text=f"{busy} is running - the scout waits until it has finished.")
            return
        if self.worker is not None and self.worker.is_alive():
            return
        self.stop.clear()

        def work():
            try:
                res = self.MS.scout(log=self._log, stop=self.stop, busy=getattr(self.app, "busy_tool", None))
                n = sum(1 for r in res if r["ok"])
                msg = (f"🔭 {n} better model(s) adopted, {len(res) - n} tried and not good enough." if res else
                       "🔭 No new models to try right now.")
            except Exception as e:      # noqa
                msg = f"✕ {e}"
            self.ui.put(lambda: (self.status.configure(text=msg), self.refresh()))
        self.worker = threading.Thread(target=work, daemon=True, name="model-scout")
        self.worker.start()


def monthly(app, delay_ms=600_000):
    from . import model_scout as MS
    if not MS.due():
        return None

    def start():
        if app.busy_tool():
            app.after(60 * 60_000, start)
            return

        def bg():
            try:
                res = MS.scout(log=app._log, busy=app.busy_tool)
                good = [r for r in res if r["ok"]]
                if good:
                    app.ui.put(lambda: app._log("🔭 Model scout adopted: " + ", ".join(r["name"] for r in good)))
            except Exception:       # noqa
                pass
        threading.Thread(target=bg, daemon=True, name="model-scout").start()
    app.after(delay_ms, start)
    return True
