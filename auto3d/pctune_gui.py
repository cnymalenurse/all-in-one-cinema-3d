# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚡ Test & tune this PC - the window (☰ Tools; opens by itself at the first start / after a hardware change)."""
import threading

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT


class TuneWindow(ctk.CTkToplevel):
    def __init__(self, app, auto=False):
        super().__init__(app)
        from . import pc_tune as PT
        from .uiq import UIQueue
        self.app, self.PT, self.ui, self.worker = app, PT, UIQueue(self), None
        self.stop = threading.Event()
        self.title("⚡ Test & tune this PC")
        self.geometry("720x620")
        self.configure(fg_color=BG)
        c = ctk.CTkFrame(self, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        c.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(c, text="⚡  Test & tune this PC", text_color=TEXT,
                     font=ctk.CTkFont(size=19, weight="bold")).pack(anchor="w", padx=18, pady=(14, 4))
        ctk.CTkLabel(c, wraplength=660, justify="left", text_color=MUTED, text=(
            "Measures what this PC really does - graphics memory (and how much is really usable), graphics card "
            "speed, the depth models, every video encoder, the processor, memory, Windows' virtual memory and the "
            "temporary-files drive - and sets the program up to work best with it. About 1-3 minutes; it stops "
            "by itself if you start a job. The result is saved and used every time the program starts.")).pack(
            anchor="w", padx=18)
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=8)
        self.go = ctk.CTkButton(row, text="⚡ Test now", fg_color=ACCENT, command=self.start)
        self.go.pack(side="left")
        ctk.CTkButton(row, text="■ Stop", width=80, fg_color=CARD_2, hover_color=BORDER,
                      command=self.stop.set).pack(side="left", padx=8)
        self.fix = ctk.CTkButton(row, text="🛠 Fix the virtual memory for me", fg_color="#f59e0b",
                                 hover_color="#d97706", command=self.fix_virtual)
        self.box = ctk.CTkTextbox(c, fg_color=CARD_2, wrap="word", height=360)
        self.box.pack(fill="both", expand=True, padx=18, pady=8)
        self.status = ctk.CTkLabel(c, text="", text_color=MUTED, wraplength=660, justify="left")
        self.status.pack(anchor="w", padx=18, pady=(0, 12))
        self.protocol("WM_DELETE_WINDOW", lambda: (self.stop.set(), self.destroy()))
        d = PT.load()
        if d:
            self._show(d)
        if auto:
            self.after(1500, self.start)

    def _line(self, m):
        def f():
            self.box.insert("end", m + "\n")
            self.box.see("end")
        self.ui.put(f)

    def _show(self, d):
        t = d.get("tuning") or {}
        m = d.get("measured") or {}
        self._line(f"Tested {d.get('when', '')}: {self.PT.summary(d)}.")
        for n in t.get("notes", []):
            self._line(n)
        if not m.get("virtual_ok", True):
            self.ui.put(lambda: self.fix.pack(side="left", padx=8))

    def start(self):
        busy = self.app.busy_tool() if hasattr(self.app, "busy_tool") else None
        if busy:
            self.status.configure(text=f"{busy} is running - the test waits until it has finished.")
            return
        if self.worker is not None and self.worker.is_alive():
            return
        self.stop.clear()
        self.box.delete("1.0", "end")

        def log(m):
            self._line(m)
            try:
                self.app._log(m)
            except Exception:       # noqa
                pass

        def work():
            try:
                d = self.PT.run(log=log, stop=self.stop, busy=getattr(self.app, "busy_tool", None))
                self._show(d)
                self.ui.put(lambda: self.status.configure(
                    text="✓ Tuned for this PC - used from now on. (Test again any time: ☰ Tools → ⚡ Test & tune.)",
                    text_color=GOOD))
                try:                                     # (the new choices are used by the next job)
                    from . import hardware
                    hardware._CACHE.clear()
                    from .sysprofile import get
                    get(refresh=True)
                except Exception:       # noqa
                    pass
            except InterruptedError:
                self.ui.put(lambda: self.status.configure(text="⚡ Test stopped - it runs again at the next start."))
            except Exception as e:      # noqa
                self.ui.put(lambda e=e: self.status.configure(text=f"✕ The test failed: {e}"))
        self.worker = threading.Thread(target=work, daemon=True, name="pc-tune")
        self.worker.start()

    def fix_virtual(self):
        try:
            self.app._pf_dialog()
        except Exception:       # noqa
            try:
                from . import pagefile
                pagefile.open_settings()
            except Exception:       # noqa
                pass


def first_start(app, delay_ms=20_000):
    """At the first start (and after a hardware change): the test opens by itself when nothing is running."""
    from . import pc_tune as PT
    if not PT.needed():
        return None

    def go():
        if app.busy_tool():
            app.after(10 * 60_000, go)
            return
        TuneWindow(app, auto=True)
    app.after(delay_ms, go)
    return True
