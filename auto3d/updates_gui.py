# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⬆ Updates window (☰ Tools → ⬆ Updates…) and the weekly check in the background (updater.py).

🔍 Check now finds newer versions, tries every one in a trial folder and tests it on this PC; only the ones that
passed get ⬆ Install. ↶ Undo last update puts the old files and your old settings back."""
import threading

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT

BAD = "#ef4444"
WARN = "#f59e0b"


class UpdatesWindow(ctk.CTkToplevel):
    def __init__(self, app, items=None):
        super().__init__(app)
        from . import updater as U
        from .uiq import UIQueue
        self.app, self.U, self.ui = app, U, UIQueue(self)
        self.stop, self.worker = threading.Event(), None
        self.items = list(items if items is not None else (U.state().get("found") or []))
        self.title("⬆ Updates")
        self.geometry("820x680")
        self.configure(fg_color=BG)
        card = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=16, pady=16)
        ctk.CTkLabel(card, text="⬆  Updates - tested on your PC first", text_color=TEXT,
                     font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w", padx=20, pady=(16, 2))
        ctk.CTkLabel(card, wraplength=760, justify="left", text_color=MUTED, text=(
            "Newer versions of the free models and tools this program uses (depth models, ffmpeg, Python packages, "
            "and the program itself). Each one is downloaded into a trial folder and tested here first - only the "
            "ones that work on this PC can be installed. Installing saves the old files and your settings, so ↶ Undo "
            "last update puts everything back. Your learned files are never touched.")).pack(anchor="w", padx=20)
        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(fill="x", padx=20, pady=(10, 4))
        self.check_btn = ctk.CTkButton(top, text="🔍 Check & test now", width=170, fg_color=ACCENT,
                                       command=self.check)
        self.check_btn.pack(side="left")
        self.undo_btn = ctk.CTkButton(top, text="↶ Undo last update", width=160, fg_color=CARD_2,
                                      hover_color=BORDER, command=self.undo)
        self.undo_btn.pack(side="left", padx=8)
        st = U.state()
        self.auto_var = ctk.BooleanVar(value=bool(st.get("auto", True)))
        ctk.CTkCheckBox(top, text="Check every week (when the PC is not busy)", variable=self.auto_var,
                        command=self._save).pack(side="left", padx=8)
        src = ctk.CTkFrame(card, fg_color="transparent")
        src.pack(fill="x", padx=20, pady=(2, 4))
        ctk.CTkLabel(src, text="Program updates from GitHub (owner/name):", text_color=MUTED).pack(side="left")
        self.src = ctk.CTkEntry(src, width=260, placeholder_text="e.g. yourname/all-in-one-cinema-3d-deluxe")
        if st.get("source"):
            self.src.insert(0, st["source"])
        self.src.pack(side="left", padx=8)
        self.src.bind("<FocusOut>", lambda e: self._save())
        self.list = ctk.CTkScrollableFrame(card, fg_color=CARD_2, corner_radius=12)
        self.list.pack(fill="both", expand=True, padx=20, pady=10)
        self.status = ctk.CTkLabel(card, text="", text_color=MUTED, wraplength=760, justify="left")
        self.status.pack(anchor="w", padx=20, pady=(0, 14))
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.refresh()

    def _save(self):
        st = self.U.state()
        st["auto"] = bool(self.auto_var.get())
        st["source"] = self.src.get().strip()
        self.U.save_state(st)

    def refresh(self):
        for w in self.list.winfo_children():
            w.destroy()
        if not self.items:
            ctk.CTkLabel(self.list, text="No updates waiting. Press 🔍 Check & test now.", text_color=MUTED).pack(
                anchor="w", padx=12, pady=12)
        for it in self.items:
            box = ctk.CTkFrame(self.list, fg_color=CARD, corner_radius=10)
            box.pack(fill="x", padx=6, pady=5)
            st = it.get("status")
            col = GOOD if st == "ready" else BAD if st == "failed" else MUTED
            word = {"ready": "✓ Ready - tested on your PC", "failed": "✕ Not recommended - your version is kept",
                    "later": "⏳ Tried later"}.get(st, "found - not tested yet")
            ctk.CTkLabel(box, text=f"{it['name']}   {it['old']} → {it['new']}", text_color=TEXT,
                         font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=12, pady=(8, 0))
            ctk.CTkLabel(box, text=word + (f" · {it['why']}" if it.get("why") else ""), text_color=col,
                         wraplength=700, justify="left").pack(anchor="w", padx=12)
            if it.get("notes"):
                ctk.CTkLabel(box, text=it["notes"][:300], text_color=MUTED, wraplength=700, justify="left",
                             font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12)
            if st == "ready":
                ctk.CTkButton(box, text="⬆ Install", width=110, fg_color=GOOD, hover_color="#16a34a",
                              command=lambda it=it: self.install(it)).pack(anchor="e", padx=12, pady=(2, 8))
            else:
                ctk.CTkLabel(box, text="").pack(pady=2)

    def _busy(self):
        return self.app.busy_tool() if hasattr(self.app, "busy_tool") else None

    def _go(self, work, label):
        if self.worker is not None and self.worker.is_alive():
            return
        self.status.configure(text=label, text_color=MUTED)

        def bg():
            try:
                msg = work()
                col = GOOD
            except Exception as e:      # noqa
                msg, col = f"✕ {type(e).__name__}: {e}", BAD
            self.ui.put(lambda: (self.status.configure(text=msg or "", text_color=col), self.refresh()))
        self.worker = threading.Thread(target=bg, daemon=True, name="updates")
        self.worker.start()

    def check(self):
        busy = self._busy()
        if busy:
            self.status.configure(text=f"{busy} is running - updates are checked when it has finished.",
                                  text_color=WARN)
            return
        self._save()
        log = getattr(self.app, "_log", print)

        def work():
            found = self.U.check_all(log=log)
            self.items = found
            self.ui.put(self.refresh)
            self.U.try_all(found, log=log, stop=self.stop, busy=self._busy)
            ready = sum(1 for f in found if f.get("status") == "ready")
            return (f"✓ {ready} update(s) ready - tested on your PC." if ready else
                    "✓ Everything is up to date." if not found else
                    "No update passed the test on this PC - your versions are kept.")
        self._go(work, "🔍 Checking and testing… (downloads go into a trial folder - nothing changes yet)")

    def install(self, it):
        busy = self._busy()
        if busy:
            self.status.configure(text=f"{busy} is running - install when it has finished.", text_color=WARN)
            return
        log = getattr(self.app, "_log", print)

        def work():
            self.U.install(it, log=log)
            self.items = [x for x in self.items if x is not it]
            return (f"⬆ {it['name']} {it['new']} installed - ↶ Undo last update puts it back."
                    + (" Restart the program to use it." if it["kind"] in ("program", "package") else ""))
        self._go(work, f"⬆ Installing {it['name']}… (the old files and your settings are saved first)")

    def undo(self):
        log = getattr(self.app, "_log", print)

        def work():
            rec = self.U.undo_last(log=log)
            return (f"↶ {rec['name']} is back to {rec['old']}, your settings too." if rec else
                    "There is no update to undo.")
        self._go(work, "↶ Undoing the last update…")

    def _close(self):
        self.stop.set()
        self.destroy()


def background_check(app, delay_ms=120_000):
    """Once a week, when the PC is not busy: check + test in the background, then a small note when something is
    ready. Never during a job (nothing is downloaded then)."""
    from . import updater as U
    if not U.due():
        return None

    def start():
        if app.busy_tool():
            app.after(30 * 60_000, start)                    # busy: try again in half an hour
            return

        def bg():
            try:
                found = U.check_all(log=lambda m: None)
                if found:
                    U.try_all(found, log=app._log, busy=app.busy_tool)
                ready = [f for f in found if f.get("status") == "ready"]
                if ready:
                    app.ui.put(lambda: _note(app, ready))
            except Exception:       # noqa
                pass
        threading.Thread(target=bg, daemon=True, name="update-check").start()
    app.after(delay_ms, start)
    return True


def _note(app, ready):
    from tkinter import messagebox
    names = "\n".join(f"  • {r['name']} {r['old']} → {r['new']}" for r in ready[:8])
    if messagebox.askyesno("⬆ Updates ready", f"{len(ready)} update(s) passed the test on this PC:\n\n{names}\n\n"
                                               "Open the Updates window to install them?"):
        UpdatesWindow(app)
