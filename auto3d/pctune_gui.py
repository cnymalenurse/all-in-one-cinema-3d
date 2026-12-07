# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚡ Test & tune this PC - the window (☰ Tools; opens by itself at the first start / after a hardware change)."""
import threading

import customtkinter as ctk

from .tutorial import ACCENT, BG, BORDER, CARD, CARD_2, GOOD, MUTED, TEXT


BUSY = "⚡ Test & tune this PC"


def running(app):
    """app.busy_tool(): a test is running, or the first-start test is still on screen -> nothing else starts."""
    w = getattr(app, "_tune_win", None)
    if getattr(app, "_tune_first", False):      # (also in the moment before the first-start window opens)
        return True
    try:
        return w is not None and w.winfo_exists() and w.holding()
    except Exception:       # noqa
        return False


class TuneWindow(ctk.CTkToplevel):
    def __init__(self, app, auto=False, modal=False, on_done=None):
        super().__init__(app)
        from . import pc_tune as PT
        from .uiq import UIQueue
        self.app, self.PT, self.ui, self.worker = app, PT, UIQueue(self), None
        self.modal, self.on_done, self._finished, self._closed = modal, on_done, False, False
        self.stop = threading.Event()
        app._tune_win = self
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
            "temporary-files drive - and sets the program up to work best with it. About 1-3 minutes. " + (
                "Please wait - the program starts as soon as the test has finished. " if modal else
                "It stops by itself if you start a job. ") +
            "The result is saved and used every time the program starts.")).pack(anchor="w", padx=18)
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=8)
        self.go = ctk.CTkButton(row, text="⚡ Test now", fg_color=ACCENT, command=self.start)
        self.go.pack(side="left")
        self.stop_btn = ctk.CTkButton(row, text="■ Stop", width=80, fg_color=CARD_2, hover_color=BORDER,
                                      command=self.stop.set)
        if not modal:                       # (the first-start test always finishes)
            self.stop_btn.pack(side="left", padx=8)
        self.close_btn = ctk.CTkButton(row, text="✓ Close", width=110, fg_color=GOOD, hover_color="#15803d",
                                       text_color="#0b1220", font=ctk.CTkFont(weight="bold"), command=self.close)
        self.fix = ctk.CTkButton(row, text="🛠 Fix the virtual memory for me", fg_color="#f59e0b",
                                 hover_color="#d97706", command=self.fix_virtual)
        self.run_box = ctk.CTkFrame(c, fg_color=CARD_2, corner_radius=10, border_width=1, border_color=ACCENT)
        self.run_lbl = ctk.CTkLabel(self.run_box, text="", text_color=TEXT, justify="left", wraplength=640,
                                    font=ctk.CTkFont(size=13, weight="bold"))
        self.run_lbl.pack(anchor="w", padx=12, pady=(8, 4))
        self.run_bar = ctk.CTkProgressBar(self.run_box, mode="indeterminate", progress_color=ACCENT)
        self.run_bar.pack(fill="x", padx=12, pady=(0, 10))
        self._t0, self._step = None, ""
        self.box = ctk.CTkTextbox(c, fg_color=CARD_2, wrap="word", height=360)
        self.box.pack(fill="both", expand=True, padx=18, pady=8)
        self.status = ctk.CTkLabel(c, text="", text_color=MUTED, wraplength=660, justify="left")
        self.status.pack(anchor="w", padx=18, pady=(0, 12))
        self.protocol("WM_DELETE_WINDOW", self._on_x)
        d = PT.load()
        if d:
            self._show(d)
        if modal:
            try:
                self.transient(app)
            except Exception:       # noqa
                pass
            self.after(100, self._hold_in_view)
        if auto:
            self.after(1500, self.start)

    # ---------------------------------------------------------- staying in view until it has finished
    def holding(self):
        return not self._closed and ((self.worker is not None and self.worker.is_alive()) or
                                     (self.modal and not self._finished))

    def _hold_in_view(self):
        """🔝 The first-start test stays in front (and keeps the program blocked) until it has finished."""
        if self._closed or not self.winfo_exists():
            return
        try:
            self.deiconify()
            self.lift()
            self.attributes("-topmost", True)
            if self.grab_current() is not self:
                self.grab_set()
        except Exception:       # noqa   (not viewable yet - tried again below)
            pass
        if not self._finished:
            self.after(1500, self._hold_in_view)

    def _on_x(self):
        if self.modal and self.holding():
            self.bell()
            self.status.configure(text="⏳ Please wait - the test finishes first, then press ✓ Close.",
                                  text_color=TEXT)
            return
        self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.modal:
            self.app._tune_first = False
        self.stop.set()
        try:
            self.grab_release()
        except Exception:       # noqa
            pass
        try:
            self.destroy()
        except Exception:       # noqa
            pass
        if self.on_done:
            try:
                self.on_done()
            except Exception:       # noqa
                pass

    def _finish(self):
        """The test has finished (or stopped / failed): ✓ Close appears; the window is no longer held on top."""
        self._finished = True
        try:
            self.attributes("-topmost", False)
            self.close_btn.pack(side="right")
            self.lift()
        except Exception:       # noqa
            pass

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
        if self.worker is not None and self.worker.is_alive():
            return
        busy = self._other_busy()
        if busy and not self.modal:
            self.status.configure(text=f"{busy} is running - the test waits until it has finished.")
            return
        self.stop.clear()
        self._finished = False
        try:
            self.close_btn.pack_forget()
        except Exception:       # noqa
            pass
        self.box.delete("1.0", "end")

        def log(m):
            self._line(m)
            if str(m).strip():
                self._step = str(m).strip().splitlines()[0][:110]
            try:
                self.app._log(m)
            except Exception:       # noqa
                pass

        def work():
            try:
                self._work(log)
            finally:
                self.ui.put(self._running_off)

        self._running_on()
        self.worker = threading.Thread(target=work, daemon=True, name="pc-tune")
        self.worker.start()

    def _other_busy(self):
        """What else is running (this test itself does not count)."""
        try:
            b = self.app.busy_tool() if hasattr(self.app, "busy_tool") else None
        except Exception:       # noqa
            b = None
        return None if b == BUSY else b

    def _running_on(self):
        """⏳ A box that keeps moving while the test works, so it is clear the program has not stopped."""
        import time
        self._t0, self._step = time.time(), "Starting the test…"
        self.go.configure(state="disabled")
        self.run_box.pack(fill="x", padx=18, pady=(4, 0), before=self.box)
        self.run_bar.start()
        self._tick()

    def _tick(self):
        if self._t0 is None or not self.winfo_exists():
            return
        import time
        el = int(time.time() - self._t0)
        self.run_lbl.configure(text=f"⏳ Still working - please wait ({el // 60}:{el % 60:02d} so far, "
                                    f"usually 1-3 minutes)\nNow: {self._step}")
        self.after(1000, self._tick)

    def _running_off(self):
        self._t0 = None
        try:
            self.run_bar.stop()
            self.run_box.pack_forget()
            self.go.configure(state="normal")
        except Exception:       # noqa
            pass
        self._finish()

    def _work(self, log):
        try:                    # (the first-start test blocks every other job, so nothing can interrupt it)
            d = self.PT.run(log=log, stop=self.stop, busy=None if self.modal else self._other_busy)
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
            self.ui.put(self._done_popup)
        except InterruptedError:
            self.ui.put(lambda: self.status.configure(text="⚡ Test stopped - it runs again at the next start."))
        except Exception as e:      # noqa
            self.ui.put(lambda e=e: self.status.configure(text=f"✕ The test failed: {e}"))

    def _done_popup(self):
        """✓ Tell the user the test has finished and where the results were saved."""
        try:
            from . import sounds
            sounds.play("done")
        except Exception:       # noqa
            pass
        try:
            from tkinter import messagebox
            path = self.PT._file()
            messagebox.showinfo("⚡ Test & tune this PC", (
                "The tests are complete.\n\nThe results have been saved to this computer and are used every "
                f"time the program starts:\n{path}\n\nPress ✓ Close to continue."), parent=self if self.winfo_exists() else self.app)
        except Exception:       # noqa
            pass

    def fix_virtual(self):
        try:
            self.app._pf_dialog()
        except Exception:       # noqa
            try:
                from . import pagefile
                pagefile.open_settings()
            except Exception:       # noqa
                pass


def first_start(app, delay_ms=1500, on_done=None):
    """At the first start (and after a hardware change) the test opens by itself before anything else, stays in
    front and blocks every other job until it has finished; ✓ Close then continues (on_done)."""
    from . import pc_tune as PT
    if not PT.needed():
        return None

    def go():
        try:
            TuneWindow(app, auto=True, modal=True, on_done=on_done)
        except Exception:       # noqa
            app._tune_first = False
            if on_done:
                on_done()
    app._tune_first = True
    app.after(delay_ms, go)
    return True
